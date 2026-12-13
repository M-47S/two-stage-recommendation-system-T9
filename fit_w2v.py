import logging
import os
from typing import Protocol, Callable, List, Any, Dict, Optional, Tuple

import numpy as np
import optuna
from gensim.models import Word2Vec, KeyedVectors
import faiss
from mlflow import pyfunc

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

LOGGER = logging.getLogger(__name__)

SEED: int = 47
TOP_K: int = 100
EVAL_FUNCTION: Optional[Callable[[List[Any], List[Any], int], float]] = None
DATA: Dict[str, Any] = {}


class W2VLike(Protocol):
    @property
    def wv(self) -> KeyedVectors: ...


def _build_index(wv: KeyedVectors, top_k: int, hnsw_threshold: int = 50000):
    item_vectors = np.ascontiguousarray(wv.get_normed_vectors(), dtype=np.float32)
    if item_vectors.shape[0] < hnsw_threshold:
        index = faiss.IndexFlatIP(item_vectors.shape[1])
    else:
        index = faiss.IndexHNSWFlat(item_vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = max(64, top_k * 4)
    index.add(item_vectors)
    return index


def _batch_recommend(
    wv: KeyedVectors,
    index,
    histories: List[List[int]],
    top_k: int,
) -> List[List[int]]:
    normed = wv.get_normed_vectors()  # (n_items, dim), строки с L2-нормой 1
    queries = np.zeros((len(histories), wv.vector_size), dtype=np.float32)
    valid_positions: List[int] = []

    for pos, history in enumerate(histories):
        idxs = [wv.key_to_index[item] for item in history if item in wv.key_to_index]
        if not idxs:
            continue  # пустая история или всё вне словаря -> холодный пользователь
        q = normed[idxs].mean(axis=0)
        n = np.linalg.norm(q)
        if n > 0:
            queries[pos] = q / n
            valid_positions.append(pos)

    results: List[List[int]] = [[] for _ in histories]
    if valid_positions:
        k = min(top_k, index.ntotal)
        _, I = index.search(queries[valid_positions], k)
        for row, pos in enumerate(valid_positions):
            results[pos] = [int(wv.index_to_key[j]) for j in I[row]]
    return results


class W2VPyFunc(pyfunc.PythonModel):
    def __init__(self, top_k: int = TOP_K, hnsw_threshold: int = 50000):
        self.top_k = top_k
        self.hnsw_threshold = hnsw_threshold

    def load_context(self, context):
        loaded_model = KeyedVectors.load(context.artifacts["w2v_model"])
        
        if hasattr(loaded_model, 'wv'):
            self.w2v = loaded_model.wv
        else:
            self.w2v = loaded_model
        
        self.index = _build_index(self.w2v, self.top_k, self.hnsw_threshold)

    def predict(self, context, model_input, params=None) -> List[List[int]]:
        histories = list(model_input["user_history"])
        return _batch_recommend(self.w2v, self.index, histories, self.top_k)


def _recall(y_rec: List[int], y_rel: List[int], k: int = TOP_K) -> float:
    return len(set(y_rec[:k]) & set(y_rel)) / max(len(y_rel), 1)


def _ndcg(y_rec: List[int], y_rel: List[int], k: int = TOP_K) -> float:
    rel = set(y_rel)
    dcg = sum(1.0 / np.log2(i + 2) for i, it in enumerate(y_rec[:k]) if it in rel)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / idcg if idcg > 0 else 0.0


def _fit_model(params: Dict[str, Any]) -> Word2Vec:
    # Корпус, seed и workers передаются отдельно, не через Optuna-параметры
    return Word2Vec(
        sentences=DATA["Train"],
        **params,
    )


def _objective(trial: optuna.Trial) -> float:
    params = {
        "vector_size": trial.suggest_categorical("vector_size", [32, 64, 128]),
        "window": trial.suggest_int("window", 2, 4),
        "negative": trial.suggest_int("negative", 5, 15),
        "sample": trial.suggest_float("sample", 1e-4, 1e-2, log=True),
        "ns_exponent": trial.suggest_float("ns_exponent", 0.5, 0.8),
        "epochs": trial.suggest_int("epochs", 3, 15),
        "sg": trial.suggest_categorical("sg", [0, 1]),
        "min_count": 1, 
        "hs": 0,
        "workers": max(1, os.cpu_count() - 1),
        "seed": SEED,
    }

    model = _fit_model(params)
    index = _build_index(model.wv, TOP_K)

    y_recs = _batch_recommend(model.wv, index, DATA["Train"], TOP_K)
    scores = [
        EVAL_FUNCTION(rec, rel, TOP_K)
        for rec, rel in zip(y_recs, DATA["Test"])
    ]
    return float(np.mean(scores))


def set_top_k(k: int) -> None:
    global TOP_K
    TOP_K = k


def set_seed(seed: int) -> None:
    global SEED
    SEED = seed
    np.random.seed(seed)


def start_train(
    train_set: List[List[int]],  # полные истории пользователей (по ним и обучаем, и рекомендации)
    test_set: List[List[int]],   # хвосты историй — релевантные айтемы для валидации
    eval_func: Optional[Callable[[List[Any], List[Any], int], float]] = None,
    n_trials: int = 50,
    verbose: bool = False,
) -> Tuple[Word2Vec, Dict[str, Any]]:
    global EVAL_FUNCTION, DATA
    assert len(train_set) == len(test_set), "train и test должны быть выровнены по пользователям"
    EVAL_FUNCTION = eval_func or _recall
    DATA = {
        "Train": train_set,
        "Test": test_set,
    }
    np.random.seed(SEED)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    study.optimize(_objective, n_trials=n_trials, show_progress_bar=verbose)
    LOGGER.info("best params=%s, best score=%.4f", study.best_params, study.best_value)
    return _fit_model(study.best_params), study.best_params

