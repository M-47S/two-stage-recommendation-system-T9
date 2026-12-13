import logging
import os
from typing import Callable, List, Any, Dict, Optional, Tuple

import numpy as np
import optuna
import polars as pl
from catboost import CatBoostRanker, Pool
from mlflow import pyfunc

LOGGER = logging.getLogger(__name__)
LOGGER.setLevel(logging.INFO) 
if not LOGGER.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    LOGGER.addHandler(handler)

SEED: int = 47
EVAL_METRIC: str = "NDCG:top=10"
DATA: Dict[str, Any] = {}


class RankerPyFunc(pyfunc.PythonModel):
    def __init__(self):
        self.model = None

    def load_context(self, context):
        self.model = CatBoostRanker()
        self.model.load_model(context.artifacts["ranker_model"])

    def predict(self, context, model_input, params=None):
        return self.model.predict(model_input)


def _prepare_train_pool(df: pl.DataFrame, cat_features: List[str]) -> Pool:
    LOGGER.info("Сортировка и подготовка категориальных признаков...")
    df = df.sort("user_id")
    df = df.with_columns([pl.col(c).cast(pl.Utf8).fill_null("missing") for c in cat_features])
    X = df.drop(["clk", "user_id", "adgroup_id", "time_stamp"])
    y = df["clk"].to_numpy()
    group_id = df["user_id"].rle_id().to_numpy()
    return Pool(data=X, label=y, group_id=group_id, cat_features=cat_features)


def _fit_model(
    params: Dict[str, Any],
    train_pool: Pool,
    val_pool: Pool,
    loss_function: str = "QueryRMSE",
) -> CatBoostRanker:
    model = CatBoostRanker(
        loss_function=loss_function,
        eval_metric=EVAL_METRIC,
        random_seed=SEED,
        thread_count=-1,
        verbose=False,
        max_ctr_complexity=1,
        border_count=64,
        od_type="Iter",
        od_wait=50,
        **params
    )
    
    model.fit(
        train_pool,
        eval_set=val_pool,
        use_best_model=True
    )
    return model


def _objective(trial: optuna.Trial) -> float:
    params = {
        "iterations": trial.suggest_int("iterations", 100, 300),
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.2, log=True),
        "depth": trial.suggest_int("depth", 4, 6),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 20.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 0.8),
        "bootstrap_type": "Bernoulli",
        "rsm": trial.suggest_float("rsm", 0.5, 0.8),
    }
    
    tuning_loss = DATA.get("tuning_loss_function", "YetiRank")
    model = _fit_model(params, DATA["Train_Pool"], DATA["Val_Pool"], tuning_loss)

    scores = model.get_best_score()
    if trial.number == 0:
        LOGGER.info(f"Structure of get_best_score(): {scores}")

    best_ndcg = 0.0
    for split_name, metrics in scores.items():
        if isinstance(metrics, dict):
            for metric_name, value in metrics.items():
                if "NDCG" in metric_name.upper():
                    best_ndcg = max(best_ndcg, value)

    if best_ndcg == 0.0:
        LOGGER.warning(f"Trial {trial.number}: NDCG not found! Available: {scores}")

    return best_ndcg


def set_seed(seed: int) -> None:
    global SEED
    SEED = seed
    np.random.seed(seed)


def start_train(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    cat_features: List[str],
    loss_function: str = "YetiRank",
    tuning_loss_function: Optional[str] = None,
    final_iterations: int = 1000,
    n_trials: int = 10,
    verbose: bool = False,
) -> Tuple[CatBoostRanker, Dict[str, Any]]:
    """
    :param loss_function: лосс для финальной модели (и по умолчанию для тюнинга).
    :param tuning_loss_function: если задан — Optuna тюнит на нём (например, "QueryRMSE"),
                                 а финал обучается на loss_function (например, "YetiRank").
    :param final_iterations: сколько итераций дать финальной модели (early_stopping остановит).
    """
    global DATA
    DATA["tuning_loss_function"] = tuning_loss_function or loss_function
    DATA["final_loss_function"] = loss_function

    LOGGER.info(f"Tuning loss: {DATA['tuning_loss_function']}, Final loss: {loss_function}")

    LOGGER.info("Подготовка Train Pool...")
    DATA["Train_Pool"] = _prepare_train_pool(train_df, cat_features)
    LOGGER.info("Подготовка Val Pool...")
    DATA["Val_Pool"] = _prepare_train_pool(val_df, cat_features)

    np.random.seed(SEED)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    study.optimize(_objective, n_trials=n_trials, show_progress_bar=verbose)
    LOGGER.info("best params=%s, best tuning score=%.4f", study.best_params, study.best_value)

    final_params = study.best_params.copy()
    final_params["iterations"] = final_iterations

    LOGGER.info(f"Обучение финальной модели (loss={loss_function}, params={final_params})")
    final_model = _fit_model(final_params, DATA["Train_Pool"], DATA["Val_Pool"], loss_function)
    return final_model, final_params


def train_final(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    cat_features: List[str],
    best_params: Dict[str, Any],
    loss_function: str = "YetiRank",
) -> CatBoostRanker:
    LOGGER.info(f"Final training with loss={loss_function}, params={best_params}")
    train_pool = _prepare_train_pool(train_df, cat_features)
    val_pool = _prepare_train_pool(val_df, cat_features)
    model = _fit_model(best_params, train_pool, val_pool, loss_function)
    return model