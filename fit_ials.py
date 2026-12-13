import logging
from typing import Protocol, Callable, List, Any, Dict, Optional, Tuple

import numpy as np
import optuna
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares
import faiss
from mlflow import pyfunc

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

LOGGER = logging.getLogger(__name__)

SEED: int = 47
TOP_K: int = 10
EVAL_FUNCTION: Optional[Callable[[List[Any], List[Any], int], float]] = None
DATA: Dict[str, Any] = {}


class ALSLike(Protocol):
    def fit(self, data: csr_matrix) -> "ALSLike": ...
    
    @property
    def user_factors(self) -> np.ndarray: ...
    
    @property
    def item_factors(self) -> np.ndarray: ...


class ALSPyFunc(pyfunc.PythonModel):
    """MLflow-обёртка: user_id → top-K adgroup_id."""

    def __init__(self, top_k: int = TOP_K, hnsw_threshold: int = 50000):
        self.top_k = top_k
        self.hnsw_threshold = hnsw_threshold
        self.user_id_to_idx = {}
        self.idx_to_item_id = np.array([])

    def load_context(self, context):
        from implicit.cpu.als import AlternatingLeastSquares as CPU_ALS

        self.als = CPU_ALS.load(context.artifacts["als_model"])
        
        mapping = np.load(context.artifacts["id_mapping"], allow_pickle=True).item()
        self.user_id_to_idx = mapping["user_id_to_idx"]
        self.idx_to_item_id = mapping["idx_to_item_id"]

        item_factors = np.ascontiguousarray(self.als.item_factors, dtype=np.float32)
        n_items = item_factors.shape[0]
        
        # Автовыбор: Flat для маленьких, HNSW для больших
        if n_items < self.hnsw_threshold:
            self.index = faiss.IndexFlatIP(item_factors.shape[1])
        else:
            self.index = faiss.IndexHNSWFlat(item_factors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efSearch = max(64, self.top_k * 4) 
            
        self.index.add(item_factors)

    def predict(self, context, model_input, params=None):
        user_ids = np.asarray(model_input["user_id"]).astype(int)
        
        valid_uids = []
        valid_indices = []
        valid_positions = []
        
        # Инициализируем пустой результат
        results = [[] for _ in range(len(user_ids))]
        
        for i, uid in enumerate(user_ids):
            internal = self.user_id_to_idx.get(int(uid))
            if internal is not None:
                valid_uids.append(uid)
                valid_indices.append(internal)
                valid_positions.append(i)
                
        if not valid_indices:
            return results # Все пользователи холодные
        
        query_vectors = np.ascontiguousarray(self.als.user_factors[valid_indices], dtype=np.float32)
        
        k = min(self.top_k, self.index.ntotal)
        scores, I = self.index.search(query_vectors, k)
        
        for batch_idx, original_pos in enumerate(valid_positions):
            # I[batch_idx] - это внутренние индексы айтемов
            recs = self.idx_to_item_id[I[batch_idx]].tolist()
            results[original_pos] = recs
            
        return results


def _recall(y_rec: List[int], y_rel: List[int], k: int = TOP_K) -> float:
    return len(set(y_rec[:k]) & set(y_rel)) / max(len(y_rel), 1)


def _ndcg(y_rec: List[int], y_rel: List[int], k: int = TOP_K) -> float:
    rel = set(y_rel)
    dcg = sum(1.0 / np.log2(i + 2) for i, it in enumerate(y_rec[:k]) if it in rel)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / idcg if idcg > 0 else 0.0


def _search(keys: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    """Top-k по inner product. keys — item_factors, queries — user_factors."""
    keys = np.ascontiguousarray(keys, dtype=np.float32)
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    index = faiss.IndexHNSWFlat(keys.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    index.add(keys)
    index.hnsw.efSearch = max(64, k * 4)
    _, I = index.search(queries, k)
    return I


def _fit_model(params: Dict[str, Any]) -> ALSLike:
    model = AlternatingLeastSquares(**params, random_state=SEED)
    model.fit(DATA["Train"])
    return model


def _objective(trial: optuna.Trial) -> float:
    params = {
        "factors": trial.suggest_int("factors", 32, 256, log=True),
        "alpha": trial.suggest_float("alpha", 1.0, 100.0, log=True),
        "regularization": trial.suggest_float("regularization", 1e-2, 10.0, log=True),
        "iterations": trial.suggest_int("iterations", 10, 20),
    }
    model = _fit_model(params)
    item_factors = model.item_factors.astype(np.float32)

    # только пользователи, которые есть в train
    u2i = DATA["user_id_to_idx"]
    valid = [(uid, rels) for uid, rels in DATA["Test"].items() if uid in u2i]
    if not valid:
        return 0.0
    test_internal = np.array([u2i[uid] for uid, _ in valid])
    y_rels = [rels for _, rels in valid]

    y_recs_int = _search(item_factors, model.user_factors[test_internal], TOP_K)
    idx2item = DATA["idx_to_item_id"]
    y_recs = [[int(idx2item[i]) for i in row] for row in y_recs_int]

    return float(np.mean([
        EVAL_FUNCTION(rec, rel, TOP_K) for rec, rel in zip(y_recs, y_rels)
    ]))


def set_top_k(k: int) -> None:
    global TOP_K
    TOP_K = k


def set_seed(seed: int) -> None:
    global SEED
    SEED = seed
    np.random.seed(seed)


def start_train(
    train_set: csr_matrix,
    test_set: Dict[int, List[int]],
    user_id_to_idx: Dict[int, int],
    idx_to_item_id: np.ndarray,
    eval_func: Optional[Callable[[List[Any], List[Any], int], float]] = None,
    n_trials: int = 50,
    verbose: bool = False,
) -> Tuple[ALSLike, Dict[str, Any]]:
    global EVAL_FUNCTION, DATA
    EVAL_FUNCTION = eval_func or _recall
    DATA = {
        "Train": train_set,
        "Test": test_set,
        "user_id_to_idx": user_id_to_idx,
        "idx_to_item_id": idx_to_item_id,
    }
    np.random.seed(SEED)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    study.optimize(_objective, n_trials=n_trials, show_progress_bar=verbose)
    LOGGER.info("best params=%s, best score=%.4f", study.best_params, study.best_value)
    return _fit_model(study.best_params), study.best_params