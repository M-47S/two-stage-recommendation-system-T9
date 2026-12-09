from polars import DataFrame
from implicit.als import AlternatingLeastSquares
from faiss import IndexFlatIP
import optuna
from numpy import ndarray, random, array
from scipy.sparse import csr_matrix

from logging import Logger
from typing import Protocol, Union, Callable, List, Any, Dict, Tuple

class ALSLike(Protocol):
    def fit(self, data: Union[ndarray, DataFrame]) -> None: ...
    
    @property
    def user_factors() -> ndarray: ... # (n_users, factors)
    
    @property
    def item_factors() -> ndarray: ... # (n_items, factors)

LOGGER = Logger(__file__)

MODEL: ALSLike | None = None
DATA: Dict[str, Tuple[List[Any], List[Any]]] = {
    "Train": [],
    "Test": []
}
VERBOSE: bool = False
EVAL_FUNCTION: Callable[[List[Any], List[Any]], float] | None = None
SEED: int = 47
TOP_K = 10

random.seed(SEED)


def __base_eval(y_rec: ndarray, y_rel: ndarray, k: int = TOP_K) -> float:
    hitrate = len(set(y_rec[:k]).intersection(set(y_rel)))
    
    recall = hitrate / len(y_rel)
    
    return recall

def __search(keys: ndarray, queries: ndarray, k: int = TOP_K) -> List[List[int]]:
    index = IndexFlatIP(keys.shape[1])
    index.add(keys)
    
    _, I = index.search(queries, k + 3)
    
    return I

def __fit_model(params: Dict[str, Any]) -> ALSLike:
    model = AlternatingLeastSquares(**params, random_state=SEED)
        
    model.fit(DATA["Train"])
    
    return model

def __objective(trial: optuna.Trial):
    factors = trial.suggest_int("factors", low=32, high=256, log=True)
    alpha = trial.suggest_float("alpha", low=1.0, high=100.0, log=True)
    regularization = trial.suggest_float("regularization", low=0.01, high=10.0, log=True)
    iterations = trial.suggest_int("iterations", low=10, high=20)
    
    params = {
        "factors": factors,
        "alpha": alpha,
        "regularization": regularization,
        "iterations": iterations
    }
    
    model = __fit_model(params=params)
    
    U_embs = model.user_factors
    I_embs = model.item_factors
    
    user_ids = array(list(DATA["Test"].keys()))
    Y_rels = DATA["Test"].values()
    
    u_embs = U_embs[user_ids]
    Y_recs = __search(I_embs, u_embs)
    
    summary = 0
    
    for y_rec, y_rel in zip(Y_recs, Y_rels):
        summary += EVAL_FUNCTION(y_rec, y_rel, TOP_K)
    
    score = summary / len(user_ids)
    
    return round(score)

def set_top_k(k: int) -> None:
    global TOP_K
    
    TOP_K = k

def set_seed(seed: int) -> None:
    global SEED
    
    SEED = seed
    
    random.seed(seed)

def start_train(
    train_set: csr_matrix, # [X_train] - User_Items matrix
    test_set: Dict[int, List], # user_id: y_rel
    eval_func: Callable[[List[Any], List[Any]], float] | None = None, # Function(y_rec, y_rel)
    n_trials: int = 50,
    verbose: bool = False 
) -> ALSLike:
    global EVAL_FUNCTION, DATA, VERBOSE
    
    VERBOSE = verbose
            
    if eval_func is None:
        EVAL_FUNCTION = __base_eval
    else:
        EVAL_FUNCTION = eval_func
        
    DATA["Train"] = train_set
    DATA["Test"] = test_set
    
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    
    study.optimize(
        __objective,
        n_trials=n_trials,
        show_progress_bar=VERBOSE
    )
    
    params = study.best_params
    
    LOGGER.info("Start final fitting...")
    final_model = __fit_model(params=params)
    LOGGER.info("Final model is ready!")   
    
    return final_model