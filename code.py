import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore", category=FutureWarning)

#Cấu hình
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
LOWER_Q, UPPER_Q = 0.01, 0.99
REMOVE_CAPPED_TARGET = True
CAP_VALUE = 5.0
COLS_TO_CLIP = ["AveRooms", "AveBedrms", "Population", "AveOccup"]
OUTPUT_DIR = "outputs"

plt.rcParams["figure.dpi"] = 150
sns.set_theme(style="whitegrid")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def out(name):
    return os.path.join(OUTPUT_DIR, name)

def rmse_score(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


#1.Làm sạch dữ liệu
DATA_CANDIDATES = [
    "california_housing.csv",
    os.path.join("data", "california_housing.csv"),
]
def load_and_clean_data():
    csv_path = next((p for p in DATA_CANDIDATES if os.path.exists(p)), None)
    if csv_path is not None:
        df = pd.read_csv(csv_path).copy()
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])
        print(f"Đọc dữ liệu cục bộ từ: {csv_path}")
    else:
        df = fetch_california_housing(as_frame=True).frame.copy()

    print("\n 1. LÀM SẠCH DỮ LIỆU")
    print(f"Kích thước gốc: {df.shape}")
    print(f"Giá trị thiếu: {int(df.isnull().sum().sum())}")

    n_dup = int(df.duplicated().sum())
    print(f"Số dòng trùng lặp: {n_dup}")
    if n_dup:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"  -> Đã loại {n_dup} dòng trùng lặp")

    capped = int((df["MedHouseVal"] >= CAP_VALUE).sum())
    print(f"Số dòng MedHouseVal bị cắt trần (>= {CAP_VALUE}): {capped} "
          f"({capped / len(df):.2%})")
    if REMOVE_CAPPED_TARGET and capped:
        df = df[df["MedHouseVal"] < CAP_VALUE].reset_index(drop=True)
        print(f"  -> Đã loại các dòng này, còn lại: {df.shape}")

    df.describe().T[["min", "50%", "mean", "max", "std"]].to_csv(
        out("stats_before_clipping.csv")
    )

    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    X_train, X_test = X_train.copy(), X_test.copy()

    clip_bounds = {}
    for col in COLS_TO_CLIP:
        low, high = X_train[col].quantile(LOWER_Q), X_train[col].quantile(UPPER_Q)
        clip_bounds[col] = (low, high)
        X_train[col] = X_train[col].clip(low, high)
        X_test[col] = X_test[col].clip(low, high)
    pd.DataFrame(clip_bounds, index=["lower", "upper"]).T.to_csv(
        out("clip_thresholds_from_train.csv")
    )

    X_train.describe().T[["min", "50%", "mean", "max", "std"]].to_csv(
        out("stats_after_clipping_train.csv")
    )

    plt.figure(figsize=(10, 8))
    corr = pd.concat([X_train, y_train], axis=1).corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.title("Ma trận tương quan Pearson (tập train)")
    plt.tight_layout()
    plt.savefig(out("correlation_heatmap.png"))
    plt.close()

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


#2.Huấn luyện & tinh chỉnh
def build_models(X_train, y_train):
    print("\n 2. HUẤN LUYỆN VÀ TINH CHỈNH SIÊU THAM SỐ")

    def linear_pipe(model):
        return Pipeline([("scaler", StandardScaler()), ("model", model)])

    specs = {
        "Linear Regression": (linear_pipe(LinearRegression()), None),
        "Ridge Regression": (
            linear_pipe(Ridge()),
            {"model__alpha": [0.01, 0.1, 1, 10, 100]},
        ),
        "Lasso Regression": (
            linear_pipe(Lasso(max_iter=20000)),
            {"model__alpha": [0.0001, 0.001, 0.01, 0.1]},
        ),
        "Random Forest": (
            RandomForestRegressor(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
            ),
            None,
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "n_estimators": [200, 400],
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 5],
            },
        ),
    }

    fitted, train_times = {}, {}
    for name, (est, grid) in specs.items():
        start = time.perf_counter()
        if grid:
            search = GridSearchCV(
                est, grid, cv=3, scoring="r2", n_jobs=-1, refit=True
            )
            search.fit(X_train, y_train)
            fitted[name] = search.best_estimator_
            print(f"{name:18s} | tham số tốt nhất: {search.best_params_}")
        else:
            est.fit(X_train, y_train)
            fitted[name] = est
            print(f"{name:18s} | dùng tham số mặc định/cố định")
        train_times[name] = time.perf_counter() - start
    return fitted, train_times


#3.Đánh giá
def evaluate_models(fitted, train_times, X_train, X_test, y_train, y_test):
    print("\n 3. ĐÁNH GIÁ MÔ HÌNH")
    rows, predictions = [], {}

    for name, model in fitted.items():
        pred_tr = model.predict(X_train)
        pred_te = model.predict(X_test)
        predictions[name] = pred_te

        cv = cross_validate(
            model, X_train, y_train, cv=CV_FOLDS, n_jobs=-1,
            scoring=("r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"),
        )

        row = {
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred_te),
            "RMSE": rmse_score(y_test, pred_te),
            "R2": r2_score(y_test, pred_te),
            "R2_Train": r2_score(y_train, pred_tr),
            "CV_R2_Mean": cv["test_r2"].mean(),
            "CV_R2_Std": cv["test_r2"].std(),
            "CV_MAE_Mean": -cv["test_neg_mean_absolute_error"].mean(),
            "CV_RMSE_Mean": -cv["test_neg_root_mean_squared_error"].mean(),
            "Train_Time_s": train_times[name],
        }
        row["Overfit_Gap(R2_Train-R2_Test)"] = row["R2_Train"] - row["R2"]
        rows.append(row)
        print(
            f"{name:18s} | MAE {row['MAE']:.4f} | RMSE {row['RMSE']:.4f} | "
            f"R2 test {row['R2']:.4f} | R2 train {row['R2_Train']:.4f} | "
            f"CV R2 {row['CV_R2_Mean']:.4f} ± {row['CV_R2_Std']:.4f}"
        )

    metrics_df = pd.DataFrame(rows).sort_values("CV_R2_Mean", ascending=False)
    metrics_df.to_csv(out("model_metrics.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, col in zip(axes, ["MAE", "RMSE", "R2"]):
        d = metrics_df.sort_values(col, ascending=(col != "R2"))
        sns.barplot(data=d, x=col, y="Model", hue="Model", palette="viridis",
                    legend=False, ax=ax)
        ax.set_title(f"So sánh {col} (tập test)")
    plt.tight_layout()
    plt.savefig(out("model_comparison.png"))
    plt.close()

    best_name = metrics_df.iloc[0]["Model"]
    print(f"\n>>> Mô hình tốt nhất theo CV R2: {best_name}")

    best_pred = predictions[best_name]
    residuals = y_test.values - best_pred

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    axes[0].scatter(y_test, best_pred, alpha=0.25, s=12)
    lo, hi = min(y_test.min(), best_pred.min()), max(y_test.max(), best_pred.max())
    axes[0].plot([lo, hi], [lo, hi], "r--", linewidth=1.5)
    axes[0].set(xlabel="Giá trị thực tế (MedHouseVal)", ylabel="Giá trị dự đoán",
                title=f"Thực tế vs Dự đoán - {best_name}")

    axes[1].scatter(best_pred, residuals, alpha=0.25, s=12)
    axes[1].axhline(0, color="r", linestyle="--", linewidth=1.5)
    axes[1].set(xlabel="Giá trị dự đoán", ylabel="Phần dư (thực tế - dự đoán)",
                title="Residual plot")

    sns.histplot(residuals, bins=50, kde=True, ax=axes[2])
    axes[2].set(xlabel="Phần dư", title="Phân phối phần dư")
    plt.tight_layout()
    plt.savefig(out("best_model_diagnostics.png"))
    plt.close()

    return metrics_df, best_name


#4.Tầm quan trọng đặc trưng
def analyze_feature_importance(fitted, best_name, X_test, y_test):
    print("\n 4. PHÂN TÍCH TẦM QUAN TRỌNG ĐẶC TRƯNG")
    features = list(X_test.columns)

    coef_df = pd.DataFrame({"Feature": features})
    for name in ["Linear Regression", "Ridge Regression", "Lasso Regression"]:
        coef_df[name] = fitted[name].named_steps["model"].coef_
    coef_df.to_csv(out("linear_coefficients.csv"), index=False)

    coef_df.set_index("Feature").sort_values("Linear Regression").plot(
        kind="barh", figsize=(9, 5.5)
    )
    plt.axvline(0, color="k", linewidth=0.8)
    plt.title("Hệ số hồi quy chuẩn hóa (Linear / Ridge / Lasso)")
    plt.xlabel("Hệ số (đơn vị: 1 độ lệch chuẩn của đặc trưng)")
    plt.tight_layout()
    plt.savefig(out("linear_coefficients.png"))
    plt.close()

    zeroed = coef_df.loc[coef_df["Lasso Regression"].abs() < 1e-8, "Feature"].tolist()
    print(f"Đặc trưng bị Lasso loại bỏ (hệ số = 0): {zeroed if zeroed else 'không có'}")

    mdi_df = pd.DataFrame({"Feature": features})
    for name in ["Random Forest", "Gradient Boosting"]:
        mdi_df[name] = fitted[name].feature_importances_
    mdi_df = mdi_df.sort_values("Gradient Boosting", ascending=False)
    mdi_df.to_csv(out("mdi_feature_importance.csv"), index=False)

    mdi_df.set_index("Feature").sort_values("Gradient Boosting").plot(
        kind="barh", figsize=(9, 5.2)
    )
    plt.title("Feature Importance (MDI) - Random Forest & Gradient Boosting")
    plt.xlabel("Mức độ đóng góp")
    plt.tight_layout()
    plt.savefig(out("mdi_importance.png"))
    plt.close()
    print("MDI:")
    print(mdi_df.to_string(index=False))

    perm = permutation_importance(
        fitted[best_name], X_test, y_test, scoring="r2",
        n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1,
    )
    perm_df = pd.DataFrame({
        "Feature": features,
        "Importance_Mean": perm.importances_mean,
        "Importance_Std": perm.importances_std,
    }).sort_values("Importance_Mean", ascending=False)
    perm_df.to_csv(out("permutation_importance.csv"), index=False)

    p = perm_df.sort_values("Importance_Mean")
    plt.figure(figsize=(9, 5.2))
    plt.barh(p["Feature"], p["Importance_Mean"], xerr=p["Importance_Std"])
    plt.title(f"Permutation Importance ({best_name}, tập test)")
    plt.xlabel("Mức giảm R2 khi hoán vị đặc trưng")
    plt.tight_layout()
    plt.savefig(out("permutation_importance.png"))
    plt.close()
    print(f"\nPermutation Importance ({best_name}):")
    print(perm_df.to_string(index=False))

def main():
    X_train, X_test, y_train, y_test = load_and_clean_data()
    fitted, train_times = build_models(X_train, y_train)
    metrics_df, best_name = evaluate_models(
        fitted, train_times, X_train, X_test, y_train, y_test
    )
    analyze_feature_importance(fitted, best_name, X_test, y_test)
    print(f"\nHoàn tất. Số liệu và biểu đồ đã lưu tại thư mục '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()

