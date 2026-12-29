#%% # IMPORT MODULES
import pandas as pd
import numpy as np
# pipeline
from sklearn.model_selection import StratifiedKFold
from pycaret.classification import (
    predict_model, plot_model, evaluate_model, get_config, calibrate_model, 
    interpret_model, # setup, compare_models, create_model, stack_models, 
    # dashboard, get_leaderboard, finalize_model, save_model, tune_model
    )
from sklearn.model_selection import StratifiedGroupKFold
from data_classes.time_ordered_k_fold import TimeOrderedKFold
from data_classes.encoder_selector import EncoderSelector
from data_classes.pipeline import PipelineUtilities
from sklearn.preprocessing import TargetEncoder
from sklearn.inspection import PartialDependenceDisplay
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import seaborn as sns
# classes
from datagetter.data_getter import DataGetter
from data_classes.dataset_class import DataSet
from data_classes.imputer import Imputer
from data_classes.colinearity import CollinearityCleaner
from data_classes.feature_adder import FeatureAdder
from data_classes.model_utility_funcs import (CommonModelTransformFunctions)
# MODEL SKLEARN
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score, 
                             recall_score, f1_score, precision_recall_curve)
import optuna
import shap
import joblib
import json
# config
import config.config as config
from config.connections import Connections
from data_classes.psi import psi_class
import datagetter.sql_query as sql_query
csv_filename = 'datagetter/dataset.csv'

dataset = config.dataset
engine = Connections.polaczenie_hurtownia_master()
sql_query.full_dataset = sql_query.full_dataset.replace(
    "main_date < GETDATE()",
    "main_date BETWEEN '2020-01-01' AND GETDATE()"
)

#%%
print("GET DATA")
DataSet.clean_reports_folder("reports", use=config.pipe["save_plots"])
df = DataGetter.get_data(
    **config.common_params,
    engine=engine,
    sql=sql_query.full_dataset,
    csv_filename=csv_filename)
#   ustawienia kolumn - pre-feature generation
df = DataGetter.dtype_conv_w_map(df, config.dtype_mapping)
df = DataGetter.dtype_conv_str_to_cat(df, columns=['user_description'])
#%%
#   generowanie kolumn
df = FeatureAdder.add_bok_features_if_needed(df, config, csv_filename, engine)
df = FeatureAdder.add_airport_features_if_needed(df, config, csv_filename, engine)
df = FeatureAdder.encode_certain_features(df, dataset)
#   ustawienia kolumn - post-feature generation
df = DataGetter.dtype_conv_w_map(df, config.dtype_mapping)
#   filtry
id_col = 'household_id'
date_col = 'main_date'
df = df.loc[~df['status_id'].isin([104, 1, 6, 0])]
df = df.sort_values(by=[id_col, date_col])
df['next_purchase_time'] = (df.groupby(id_col)[date_col]
                            .diff().shift(-1).dt.days)
df['next_purchase_time'] = df['next_purchase_time'].fillna(9999)
if True:
    df = df.loc[df['next_purchase_time'] >= 30]
else:
    if "row_multi" in df.columns:
        df = df.query("row_multi == 1")
        df = df.drop(columns=["row_multi"])
df = df.loc[((df['main_date'] >= pd.to_datetime('2021-05-01'))
            & (df['main_date'] < pd.to_datetime('2024-01-01')))]
#df = df.query("nth_purch_potential == 1")
#   ustawienia kolumn - post-feature generation
df = DataGetter.dtype_conv_w_map(df, config.dtype_mapping)
#   wstępne czyszczenie
df = Imputer.fill_miss_tail_w_avg(df, config.cols_fill_tail, 'main_date')
df = Imputer.fill_miss_w_avg(df, cols=config.cols_to_fill)
df = DataGetter.convert_missing_to_nan(df, config)
#   drop cols
df = DataGetter.drop_cols(df, cols=list(dict.fromkeys(config.drop_cols)))
df, _ = DataGetter.low_var_cols(df, remove=True)
#   select cols 
if dataset.get("predefined_features"):
    all_cols = ([dataset["target_col"]] + config.alt_cols 
                + config.date_cols + config.features + config.other_cols)
    df = df[list(dict.fromkeys(all_cols))]
#   sampling
df = DataGetter.apply_turbo_sampling(df, dataset, config.seed)
#   przegląd zbioru
DataGetter.validate_cols(df, config.dtype_mapping.keys()) # viz
DataGetter.check_missing_data(df)                         # viz
DataGetter.print_class_distribution(df, dataset["target_col"])
#dtale.show(df.head())                                     # viz

# %%
print("SPLIT DATASET")
ds = DataSet(df, target_col=dataset["target_col"] 
               , alt_cols=config.alt_cols
               , other_cols=config.other_cols
               , date_cols=['main_date'])
DataSet.split_test_set(ds, config)
if "cv_folds" in dataset:
    skf = (StratifiedKFold(
        dataset["cv_folds"], shuffle=True, random_state=config.seed))
    tokf = TimeOrderedKFold(n_splits=dataset["cv_folds"])
    sgkf = (StratifiedGroupKFold(
        dataset["cv_folds"], shuffle=True, random_state=config.seed))
    cv = skf
    ds.cv_generic(cv, X=ds.df)
else: 
    cv = None
    sgkf = None
#   list of cols & colinearity
list_num_cols = ds.X.select_dtypes(['int', 'float']).columns.tolist()
list_cat_cols = ds.X.select_dtypes(['object', 'category']).columns.tolist()
list_num_neg_cols = DataGetter.check_negative_values(df)
DataGetter.print_class_distribution(df=pd.concat([ds.X, ds.y], axis=1), 
                                    target_col=dataset["target_col"])
CollinearityCleaner.rm_colinear_cols(ds, config, list_num_cols, list_cat_cols, 
                                     config.f_selection["colinearity_analyser"])

#%%
print("CREATE PIPELINE")
enc_selector = (EncoderSelector(config.pipe["cat_cardinality"], list_cat_cols)
                .fit(ds.X))
target_enc = TargetEncoder(target_type=dataset["target_type"], smooth='auto', 
                           shuffle=True, random_state=config.seed)
pipeline = PipelineUtilities()
pipe = pipeline.build_pipeline(
    imp_custom_mapping=config.imp_custom_mapping,
    list_num_negative_cols=list_num_neg_cols,
    list_num_cols=list_num_cols,
    list_cat_cols=list_cat_cols,
    target_enc_cols=enc_selector.target_encoding_cols_,
    onehot_enc_cols=enc_selector.onehot_encoding_cols_,
    target_col=ds.target_col,
    pipe_params=config.pipe, 
    random_state=config.seed,
    verbose=config.verbose,
    target_type=dataset["target_type"])
pipe    # viz

#%%
print("DATA FOR ANY TYPE OF MODEL")
ds, list_cat_cols = pipeline.prepare_before_pycaret(
    ds, pipeline, pipe, list_cat_cols, config.pipe["b4pycaret"])
#   train data
train_df = pd.concat([
    ds.y if ds.trans_y is None or not config.pipe["b4pycaret"] else ds.trans_y, 
    ds.X if not config.pipe["b4pycaret"] else ds.trans_X
    ], axis=1)
train_df[ds.target_col] = train_df[ds.target_col].astype(int)
#   test data
test_df = pd.concat([
    ds.y_test_all,
    ds.X_test_all
    ], axis=1)
test_df[ds.target_col] = test_df[ds.target_col].astype(int)
#   feature selection
if config.f_selection["feature_selection"]:
    if config.f_selection["RFE_method"] == "loop": 
        n_features_list = list(range(1, 200, 1))
        rfe_models, rfe_metrics, selected_features = (
            PipelineUtilities.try_all_n_features(
            n_features_list, train_df, test_df, ds, config, df, list_cat_cols, 
            sgkf, cv, pipeline, PipelineUtilities, target_enc, 
            config.pipe["cat_cardinality"], use_cv_selection=False))
        pycaret_selection = False
    elif config.f_selection["RFE_method"] == "single":
        find_best_n_with_cv = True
        train_df_rfe, test_df_rfe, selected_features = (
            pipeline.select_features_rfe_with_lgbm(
                train_df, test_df, ds, config, execute=True,
                n_features_to_select=config.f_selection["n_features"], 
                use_cv_selection=find_best_n_with_cv))
        pycaret_selection = False
    elif config.f_selection["RFE_method"] == "pycaret":
        pycaret_selection = True
    raise SystemExit
else:
    train = train_df
    test = test_df
    pycaret_selection = False
#   restore cols
if config.restore:
    cols_to_add = [col for col in config.restore if col not in train.columns]
    train = train.join(df[cols_to_add], how='left')
    test = test.join(df[cols_to_add], how='left')
#   data_cols
date_cols = [col for col in (ds.date_cols or []) if col in ds.df.columns]
if date_cols:
    train = train.join(df[date_cols], how='left')
    test = test.join(df[date_cols], how='left')
#   rest of variables
fold_strategy = sgkf if config.pipe["b4pycaret"] else cv
fold_groups = ds.fold_map if config.pipe["b4pycaret"] else None
cat_features = [col for col in list_cat_cols if col in train.columns.tolist()]
# special filters
if False:
    train = train.join(df[['phone_action_1', 'email_action_5']], how='left')
    if True:
        train = train.loc[train['phone_action_1'].notna()]
    else:
        train = train.loc[train['email_action_5'].notna()]
    train = train.drop(columns=['phone_action_1', 'email_action_5'])
    test = test.join(df[['phone_action_1', 'email_action_5']], how='left')
    if True:
        test = test.loc[test['phone_action_1'].notna()]
    else:
        test = test.loc[test['email_action_5'].notna()]
    test = test.drop(columns=['phone_action_1', 'email_action_5'])
# sklearn df
X_train = train.drop(columns=[ds.target_col] + ds.date_cols)
y_train = train[ds.target_col]
X_test = test.drop(columns=[ds.target_col] + ds.date_cols)
y_test = test[ds.target_col]

#%%
if cv is not None:
    for fold_num in range(dataset["cv_folds"]):
        val_idx = ds.fold_map[ds.fold_map == fold_num].index
        val_dates = ds.df.loc[val_idx, "main_date"]
        is_sorted = val_dates.is_monotonic_increasing
        print(f"Fold {fold_num + 1}")
        print(f"Min date: {val_dates.min()}, Max date: {val_dates.max()}")
        print(f"Sorted: {is_sorted}")
        print("-" * 40)


#%% MODEL - SKLEARN -----------
pycaret_viz = False 
base_model = None
use_optuna = False
use_calibration = True
threshold = 0.295 #  0.306
params = {
    'max_depth': 6,
    'num_leaves': 85,
    'learning_rate': 0.4252855262581736,
    'n_estimators': 97,
    'subsample_for_bin': 20939,
    'min_split_gain': 0.4315742176594859,
    'min_child_weight': 0.14828546799639075,
    'min_child_samples': 517,
    'subsample': 0.6025099298395489,
    'colsample_bytree': 0.6644049294813017,
    'colsample_bynode': 0.5355571300199268,
    'reg_alpha': 0.43028534327245993,
    'reg_lambda': 0.9472395962214282,
    'scale_pos_weight': 1.7387781257610269,
    'objective': 'binary',
    'boosting_type': 'dart',
    'random_state': 42,
    'force_row_wise': True
    }

def kontrast_score(y_true, y_score):
    import pandas as pd
    df = pd.DataFrame({'label': y_true, 'score': y_score})
    grouped = df.groupby('label')['score'].mean()
    if 0 in grouped and 1 in grouped:
        return float(grouped[1] - grouped[0])
    return 0.0

# %% OPTUNA 
if use_optuna:
    def objective(trial):
        # Przestrzeń hiperparametrów
        params = {
            'boosting_type': 'dart',
            'objective': 'binary',
            'max_depth': trial.suggest_int('max_depth', 1, 6),
            'num_leaves': trial.suggest_int('num_leaves', 10, 100),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.5, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 10, 100),
            'subsample_for_bin': trial.suggest_int('subsample_for_bin', 20000, 200000),
            'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 1.0),
            'min_child_weight': trial.suggest_float('min_child_weight', 0.0, 1.0),
            'min_child_samples': trial.suggest_int('min_child_samples', 500, 1000),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'colsample_bynode': trial.suggest_float('colsample_bynode', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
            'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 1.0),
            'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1.0, 5.0),
            'random_state': 42,
            'class_weight': None,
            'force_row_wise': True
        }

        clf = LGBMClassifier(**params)
        pipeline = Pipeline([
            ('preprocessing', pipe),
            ('classifier', clf)
        ])

        # Przygotuj zbiór tylko z kolumną main_date dla odpowiednich indeksów
        X_split_base = ds.date_df.loc[X_train.index, ["main_date"]].copy()
        X_split_base["main_date"] = pd.to_datetime(X_split_base["main_date"])

        kontrasty = []
        
        n = len(X_train)

        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_split_base, y_train), 1):
            try:
                if max(train_idx) < n and max(val_idx) < n:
                    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                    y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                else:
                    raise IndexError
            except IndexError:
                X_tr, X_val = X_train.loc[train_idx], X_train.loc[val_idx]
                y_tr, y_val = y_train.loc[train_idx], y_train.loc[val_idx]

            pipeline.fit(X_tr, y_tr)
            y_pred = pipeline.predict(X_val)
            del(y_pred)
            y_proba = pipeline.predict_proba(X_val)[:, 1]

            kontrast = kontrast_score(y_val, y_proba)
            kontrasty.append(kontrast)

        return sum(kontrasty) / len(kontrasty)  # Maksymalizujemy

    # Tworzenie i uruchomienie optymalizacji

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=50) 

    # Najlepsze parametry
    print("best_params")
    print(study.best_params)

    best_params = study.best_params
    best_params.update({
        'objective': 'binary',
        'boosting_type': 'dart',
        'random_state': 42
    })
    final_model = LGBMClassifier(**best_params)
    best_params


#%% SKLEARN PIPELINE
if use_calibration:
    from sklearn.calibration import CalibratedClassifierCV
    clf = LGBMClassifier(**params)
    calibrated_clf = CalibratedClassifierCV(clf, method='sigmoid', cv=5)
    full_pipeline = Pipeline([
        ('preprocessing', pipe),
        ('classifier', calibrated_clf)
    ])
else: 
    clf = LGBMClassifier(**params)
    full_pipeline = Pipeline([
        ('preprocessing', pipe),
        ('classifier', clf)
    ])

fold_results = []
if cv is not None:
    X_split_base = ds.date_df.loc[X_train.index, ["main_date"]].copy()
    X_split_base["main_date"] = pd.to_datetime(X_split_base["main_date"])
    n = len(X_train)

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_split_base, y_train), 1):
        # Sprawdzenie typu indeksów
        is_iloc = np.issubdtype(type(train_idx[0]), np.integer) and max(train_idx) < n
        get = (X_train.iloc, y_train.iloc) if is_iloc else (X_train.loc, y_train.loc)

        X_tr, X_val = get[0][train_idx], get[0][val_idx]
        y_tr, y_val = get[1][train_idx], get[1][val_idx]

        full_pipeline.fit(X_tr, y_tr)
        y_proba = full_pipeline.predict_proba(X_val)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)

        fold_results.append({
            'Fold': fold_idx,
            'AUC': round(roc_auc_score(y_val, y_proba), 4),
            'F1 Score': round(f1_score(y_val, y_pred), 4),
            'Recall': round(recall_score(y_val, y_pred), 4),
            'Precision': round(precision_score(y_val, y_pred), 4),
            'Accuracy': round(accuracy_score(y_val, y_pred), 4),
            'Kontrast': round(kontrast_score(y_val, y_proba), 4)
        })

    df_results = pd.DataFrame(fold_results)
    avg = df_results.mean(numeric_only=True).round(4)
    avg['Fold'] = 'Average'
    df_results = pd.concat([
        df_results,
        pd.DataFrame([avg])
    ], ignore_index=True)

else:
    full_pipeline.fit(X_train, y_train)
    df_results = None
df_results

#%%
y_proba_test = full_pipeline.predict_proba(X_test)[:, 1]
y_pred_test = (y_proba_test >= threshold).astype(int)
pred = X_test.copy()
pred[dataset["target_col"]] = y_test.values
pred['prediction_label'] = y_pred_test
pred['prediction_score'] = y_proba_test
test_results = pd.DataFrame([{
    'Zbiór': 'Test',
    'AUC': round(roc_auc_score(y_test, y_proba_test), 4),
    'F1 Score': round(f1_score(y_test, y_pred_test), 4),
    'Recall': round(recall_score(y_test, y_pred_test), 4),
    'Precision': round(precision_score(y_test, y_pred_test), 4),
    'Accuracy': round(accuracy_score(y_test, y_pred_test), 4),
    'Kontrast': round(kontrast_score(y_test, y_proba_test), 4)
}])
test_results

#%% Best Threshold
precision, recall, thresholds = precision_recall_curve(y_test, y_proba_test)
f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
best_idx = f1_scores.argmax()
best_threshold = thresholds[best_idx]
print(f"Optymalny próg: {best_threshold:.3f}")


#%% Finalize Model
if True:
    full_pipeline.fit(X_train, y_train)
    loaded_model = joblib.load("return_model.pkl")
    y_pred_loaded = loaded_model.predict_proba(X_test)[:, 1]

    y_proba_test_fin = full_pipeline.predict_proba(X_test)[:, 1]
    y_pred_test_fin = (y_proba_test_fin >= threshold).astype(int)
    pred_fin = X_test.copy()
    pred_fin[dataset["target_col"]] = y_test.values
    pred_fin['prediction_label'] = y_pred_test_fin
    pred_fin['prediction_score'] = y_proba_test_fin
    test_results_fin = pd.DataFrame([{
        'Zbiór': 'Test',
        'AUC': round(roc_auc_score(y_test, y_proba_test_fin), 4),
        'F1 Score': round(f1_score(y_test, y_pred_test_fin), 4),
        'Recall': round(recall_score(y_test, y_pred_test_fin), 4),
        'Precision': round(precision_score(y_test, y_pred_test_fin), 4),
        'Accuracy': round(accuracy_score(y_test, y_pred_test_fin), 4),
        'Kontrast': round(kontrast_score(y_test, y_proba_test_fin), 4)
    }])
    if False: 
        joblib.dump(full_pipeline, "model_objects/return_model.pkl")
    test_results_fin


# VIZUALS ---------

#%% VIZ: Sanity Check 
sns.kdeplot(data=pred, x='prediction_score', hue=dataset["target_col"])
plt.title('Rozkład prediction_score względem next_purchase_in_18m')
plt.xlabel('Prediction score')
plt.ylabel('Gęstość')
plt.grid(False)
for label in pred[dataset["target_col"]].unique():
    median_val = pred.loc[pred[dataset["target_col"]] == label, 
                          'prediction_score'].median()
    plt.axvline(median_val, linestyle='-', label=f'Median: {label}', alpha=0.1)
plt.legend()
plt.show()


#%% # PSI
# baseline: predykcje train
col_tran = pipe.named_steps["preprocessing"].named_steps["col_transformer"]
onehot_cols = CommonModelTransformFunctions.get_onehot_enc_trans_cols(col_tran)

baseline_combined_df = CommonModelTransformFunctions.prepare_combined_df(
    X=X_train,
    pipeline=full_pipeline,
    onehot_cols=enc_selector.onehot_encoding_cols_,
    onehot_trans_cols=onehot_cols
)
current_combined_df = CommonModelTransformFunctions.prepare_combined_df(
    X=X_test,
    pipeline=full_pipeline,
    onehot_cols=enc_selector.onehot_encoding_cols_,
    onehot_trans_cols=onehot_cols
)
DataGetter.describe_col_dist(baseline_combined_df, "salesGroup_id")

if True: 
    baseline_combined_df.head(5).to_pickle("model_objects/return_baseline.pkl")
    baseline_dist = psi_class.prepare_baseline_dist(baseline_combined_df)
    with open("model_objects/return_baseline_distribution.json", "w", 
              encoding="utf-8") as f:
        json.dump(baseline_dist, f, ensure_ascii=False, indent=2)

psi_results = []
columns_to_check = baseline_combined_df.columns
for col in columns_to_check:
    print(f"==== Kolumna: {col} ====")
    psi_col_expected = baseline_combined_df[col]
    psi_col_actual = current_combined_df[col]

    psi_value, psi_df = psi_class.calculate_psi(
        expected=psi_col_expected,
        actual=psi_col_actual,
        buckets=10,
        bucket_type='quantiles'
    )
    psi_results.append({
        "column": col,
        "PSI": psi_value
    })
    
    psi_class.plot_density_comparison(
        psi_col_expected,
        psi_col_actual,
        psi=psi_value,
        title=f"Density plot: Train vs Test for '{col}'"
    )

psi_summary_df = pd.DataFrame(psi_results)
print("\n=== Zbiorcze wyniki PSI ===")
print(psi_summary_df.sort_values(by="PSI", ascending=False))


#%% VIZ: Metrics per group
for groupby_col in ["nth_purch_potential", "startAt_woy", "dept_id", "main_date"]:
    for metric in ["AUC", "Recall"]:
        kwargs = {
            "pred_df": pred,
            "target_col": dataset["target_col"],
            "df": df.loc[X_test.index],
            "groupby_col": groupby_col,
            "metric": metric,
            "verbose": False,
            "plot": True,
            "chart_title": (
                f"{metric} wg {groupby_col} (próbka testowa 10% zbioru)")
        }
        if groupby_col == "nth_purch_potential":
            kwargs["end_group"] = 10
        if groupby_col == "main_date":
            kwargs["group_by_month"] = True
        _ = PipelineUtilities.evaluate_model_by_group_old(**kwargs)

# %% LIFT & GAIN 
if pycaret_viz:
    for plot in ['lift', 'gain']: 
        plot_model(base_model, plot=plot)
else: 
    import scikitplot as skplt
    y_probas = full_pipeline.predict_proba(X_test)
    skplt.metrics.plot_cumulative_gain(y_test, y_probas)
    plt.show()
    skplt.metrics.plot_lift_curve(y_test, y_probas)
    plt.show()

#%% Precision-Recall Curve
if not pycaret_viz:
    skplt.metrics.plot_precision_recall(
        y_test, full_pipeline.predict_proba(X_test), "Precision-Recall Curve")
    plt.show()

#%% Calibration
if pycaret_viz:
    calibrated = calibrate_model(base_model)
    pred_holdout_cal = predict_model(calibrated, probability_threshold=0.5)
    plot_model(calibrated, plot = 'calibration')
else: 
    prob_true, prob_pred = calibration_curve(y_test, full_pipeline.predict_proba(X_test)[:, 1], n_bins=10)
    plt.figure(figsize=(7, 5))
    plt.plot(prob_pred, prob_true, marker='o', label='Model')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Idealna kalibracja')
    plt.title('Wykres kalibracji')
    plt.xlabel('Przewidywane prawdopodobieństwo')
    plt.ylabel('Rzeczywista częstość pozytywnej klasy')
    plt.legend()
    plt.grid(True)
    plt.show()

#%% # VIZ: Feature Importance: 
if pycaret_viz:
    evaluate_model(base_model)
#%% # VIZ: # Morris:
if pycaret_viz:
    interpret_model(base_model, plot='msa')
#%% # VIZ: SHAP
if pycaret_viz:
    interpret_model(base_model)
else: 
    fitted_model = full_pipeline.named_steps['classifier']
    preprocessor = full_pipeline.named_steps['preprocessing']
    X_test_transformed = preprocessor.transform(X_test)
    try:
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        feature_names = None
    explainer = shap.Explainer(fitted_model, X_test_transformed)
    shap_values = explainer(X_test_transformed, check_additivity=False)
    shap.summary_plot(shap_values, X_test_transformed, 
                      feature_names=feature_names)

#%% VIZ: Partial Dependency Display (PDP)
features = ["nth_purch_potential"]
if pycaret_viz:
    X_transformed = get_config('X_train_transformed')
    for feature in features: 
        PartialDependenceDisplay.from_estimator(
            base_model, X_transformed, features=[feature])
        plt.show()
else: 
    for feature in features: 
        pd_display = PartialDependenceDisplay.from_estimator(
            estimator=full_pipeline, 
            X=X_test, 
            kind='average', 
            features=[feature])
        pd_display.axes_[0, 0].set_xlim(0, 10)
        pd_display.axes_[0, 0].set_ylim(0.3, 0.6)
    plt.show()

# VIZ: Validation metric per n_features from results in CSV
if False:
    import config.config as config
    if config.viz["metrics_per_n_features"]:
        for metric in ["AUC", "Recall", "Prec.", "F1"]:
            FeatureAdder.plot_metric_per_n_features(range(10, 60, 1), metric)
        raise SystemExit

#   Positive Class Base Rate per group 
if False:
    from datagetter.data_getter import DataGetter
    if config.viz["base_rate"]:
        DataGetter.plot_target_pct_per_group(
            df, dataset["target_col"], group_by="main_date", group_by_month=True)
        for groupby_col in ["dept_id", "nth_purch_potential"]:
            DataGetter.plot_target_pct_per_group(
                df, dataset["target_col"], group_by=groupby_col, x_range=(1, 12))

# %%