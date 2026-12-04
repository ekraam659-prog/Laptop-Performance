"""Laptop-performance data-mining agent.
Supports the five required algorithms:
Apriori, Decision Tree, Naive Bayes, K-Means, Simple Linear Regression.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error,
    precision_recall_fscore_support, r2_score, silhouette_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = [
    "CPU_Usage_Percentage", "RAM_Usage_Percentage", "Open_Browser_Tabs",
    "Running_Background_Apps", "Heavy_Software_Active",
    "Continuous_Operating_Hours", "Battery_Charging_Status",
    "Cooling_Pad_Used", "Room_Temperature_C",
]
TARGET = "System_Lag_Status"
ALGORITHMS = ["Apriori", "Decision Tree", "Naive Bayes", "K-Means",
              "Simple Linear Regression"]


@dataclass
class AgentState:
    data: pd.DataFrame | None = None
    X_train: pd.DataFrame | None = None
    X_test: pd.DataFrame | None = None
    y_train: pd.Series | None = None
    y_test: pd.Series | None = None
    models: dict[str, Any] = field(default_factory=dict)
    metrics: pd.DataFrame | None = None
    confusion_matrices: dict[str, pd.DataFrame] = field(default_factory=dict)
    reports: dict[str, dict] = field(default_factory=dict)
    algorithm_analysis: dict[str, dict] = field(default_factory=dict)
    apriori_rules: pd.DataFrame | None = None
    kmeans: dict[str, Any] | None = None
    linear_regression: dict[str, Any] | None = None
    last_task: str = ""


class InputHandler:
    def receive(self, user_input: str) -> str:
        text = str(user_input or "").strip()
        if not text:
            raise ValueError("اكتب طلبًا قصيرًا أولًا، مثل: حلل البيانات كاملة.")
        return text


class CommandParser:
    _marks = re.compile(r"[\u0617-\u061A\u064B-\u0652]")

    def normalize(self, text: str) -> str:
        text = text.lower().translate(str.maketrans("أإآىة", "ااايه"))
        text = self._marks.sub("", text)
        return re.sub(r"[^\w\s%]+", " ", text).replace("_", " ").strip()

    def parse(self, command: str) -> str:
        text = self.normalize(command)
        words = set(text.split())
        has = lambda *items: any(item in text or item in words for item in items)
        if has("حلل", "تحليل", "analyze", "analyse", "analysis") and has(
            "بيانات", "data", "dataset", "كامله", "كامل", "complete", "full"
        ):
            return "full_analysis"
        if has("قارن", "مقارنه", "compare", "comparison") and has(
            "نموذج", "نماذج", "model", "models", "خوارزم", "algorithm", "algorithms"
        ):
            return "compare"
        if has("رسم", "مخطط", "بياني", "chart", "plot", "graph", "roc"):
            return "chart"
        if has("تقرير", "ملخص", "summary", "report"):
            return "report"
        if has("قيم", "تقييم", "مقاييس", "نتائج", "evaluate", "evaluation",
               "metrics", "performance", "confusion"):
            return "evaluate"
        if has("درب", "تدريب", "شغل", "train", "fit"):
            return "train"
        if has("معالجه", "نظف", "تنظيف", "preprocess", "clean", "prepare"):
            return "preprocess"
        if has("حمل", "تحميل", "استكشف", "استكشاف", "بيانات", "data",
               "dataset", "load", "explore"):
            return "explore"
        if has("مساعده", "اوامر", "help", "command", "commands"):
            return "help"
        return "question"


class TaskExecutor:
    def __init__(self, data_file: str | Path, state: AgentState):
        self.data_file = Path(data_file)
        self.state = state

    @staticmethod
    def _error(message: str) -> dict:
        return {"ok": False, "message": message}

    def _clear_results(self):
        self.state.models.clear()
        self.state.metrics = None
        self.state.confusion_matrices.clear()
        self.state.reports.clear()
        self.state.algorithm_analysis.clear()
        self.state.apriori_rules = None
        self.state.kmeans = None
        self.state.linear_regression = None

    def load_data(self) -> dict:
        if not self.data_file.exists():
            return self._error(f"ملف البيانات غير موجود: {self.data_file.name}. ضعه بجانب التطبيق.")
        try:
            df = pd.read_csv(self.data_file)
        except Exception as exc:
            return self._error(f"تعذر قراءة ملف البيانات: {exc}")
        missing = [c for c in [*FEATURES, TARGET] if c not in df.columns]
        if missing:
            return self._error("الأعمدة المطلوبة غير موجودة: " + ", ".join(missing))
        self.state.data = df.copy()
        self.state.last_task = "load"
        self._clear_results()
        return {"ok": True, "rows": len(df), "columns": len(df.columns), "preview": df.head(8)}

    def explore(self) -> dict:
        if self.state.data is None:
            result = self.load_data()
            if not result["ok"]:
                return result
        df = self.state.data
        return {
            "ok": True, "rows": len(df), "columns": len(df.columns),
            "preview": df.head(8),
            "missing_values": df.isna().sum().rename("Missing").to_frame(),
            "class_distribution": df[TARGET].value_counts(dropna=False)
                .rename_axis("Class").reset_index(name="Count"),
        }

    def preprocess(self) -> dict:
        if self.state.data is None:
            result = self.load_data()
            if not result["ok"]:
                return result
        before = len(self.state.data)
        df = self.state.data.copy()
        for c in FEATURES:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
        df = df.drop_duplicates().dropna(subset=[*FEATURES, TARGET]).copy()
        if df.empty:
            return self._error("لم يبق أي سجل صالح بعد المعالجة.")
        df[TARGET] = df[TARGET].astype(int)
        self.state.data = df
        self.state.last_task = "preprocess"
        self._clear_results()
        return {"ok": True, "before": before, "after": len(df), "removed": before - len(df)}

    def _split(self):
        X, y = self.state.data[FEATURES], self.state.data[TARGET]
        counts = y.value_counts()
        if len(counts) < 2:
            return self._error("عمود الهدف يحتوي على فئة واحدة فقط.")
        if counts.min() < 2:
            return self._error("كل فئة تحتاج إلى سجلين على الأقل.")
        try:
            self.state.X_train, self.state.X_test, self.state.y_train, self.state.y_test = train_test_split(
                X, y, test_size=0.25, random_state=42, stratify=y
            )
        except ValueError as exc:
            return self._error(f"تعذر تقسيم البيانات: {exc}")
        return {"ok": True}

    def train(self) -> dict:
        if self.state.data is None or self.state.last_task not in {"preprocess", "train", "evaluate", "compare"}:
            result = self.preprocess()
            if not result["ok"]:
                return result
        result = self._split()
        if not result["ok"]:
            return result

        minority = int(self.state.y_train.value_counts().min())
        sampler = SMOTE(random_state=42, k_neighbors=min(5, minority - 1)) if minority >= 2 else RandomOverSampler(random_state=42)
        self.state.models = {
            "Decision Tree": ImbPipeline([
                ("balance", sampler),
                ("model", DecisionTreeClassifier(max_depth=5, random_state=42)),
            ]),
            "Naive Bayes": ImbPipeline([
                ("balance", sampler),
                ("model", GaussianNB()),
            ]),
        }
        try:
            for model in self.state.models.values():
                model.fit(self.state.X_train, self.state.y_train)
        except Exception as exc:
            self.state.models.clear()
            return self._error(f"حدثت مشكلة أثناء تدريب نماذج التصنيف: {exc}")
        self.state.last_task = "train"
        return {"ok": True, "train_rows": len(self.state.X_train), "test_rows": len(self.state.X_test)}

    def _apriori(self):
        df = self.state.data[FEATURES].copy()
        for c in FEATURES:
            if df[c].nunique() <= 2:
                df[f"__{c}"] = df[c].astype(str).map(lambda x: f"{c}={x}")
            else:
                med = df[c].median()
                df[f"__{c}"] = np.where(df[c] >= med, f"{c}=High", f"{c}=Low")
        transactions = [
            {str(row[f"__{c}"]) for c in FEATURES} for _, row in df.iterrows()
        ]
        n = len(transactions)
        min_count = max(2, int(np.ceil(n * 0.20)))
        support_counts = {}
        current = {
            frozenset([item]): sum(item in t for t in transactions)
            for item in sorted({x for t in transactions for x in t})
        }
        current = {k: v for k, v in current.items() if v >= min_count}
        support_counts.update(current)

        k = 2
        while current and k <= 3:
            prev = list(current)
            candidates = set()
            for a, b in combinations(prev, 2):
                u = a | b
                if len(u) == k and all(
                    frozenset(s) in support_counts
                    for s in combinations(u, k - 1)
                ):
                    candidates.add(frozenset(u))
            current = {}
            for cand in candidates:
                count = sum(cand.issubset(t) for t in transactions)
                if count >= min_count:
                    current[cand] = count
            support_counts.update(current)
            k += 1

        rules = []
        for itemset, count in support_counts.items():
            if len(itemset) < 2:
                continue
            for r in range(1, len(itemset)):
                for ant_tuple in combinations(itemset, r):
                    ant = frozenset(ant_tuple)
                    con = itemset - ant
                    ant_count = support_counts.get(ant, 0)
                    con_count = support_counts.get(con, 0)
                    if not ant_count or not con_count:
                        continue
                    confidence = count / ant_count
                    con_support = con_count / n
                    if confidence >= 0.60:
                        rules.append({
                            "Antecedent": ", ".join(sorted(ant)),
                            "Consequent": ", ".join(sorted(con)),
                            "Support": count / n,
                            "Confidence": confidence,
                            "Lift": confidence / con_support,
                        })
        rules_df = pd.DataFrame(rules)
        if not rules_df.empty:
            rules_df = rules_df.sort_values(["Lift", "Confidence"], ascending=False).head(20)
        else:
            rules_df = pd.DataFrame(columns=["Antecedent", "Consequent", "Support", "Confidence", "Lift"])
        analysis = {
            "type": "Association Rule Mining",
            "purpose": "اكتشاف الأنماط والعلاقات المتكررة بين مؤشرات أداء اللابتوب.",
            "method": "Apriori، minimum support = 20%، minimum confidence = 60%، وأقصى طول للقاعدة 3 عناصر.",
            "result": f"تم استخراج {len(rules_df)} قاعدة ارتباط في النتائج المعروضة.",
        }
        return rules_df, analysis

    def _kmeans(self):
        X = self.state.data[FEATURES]
        scaler = StandardScaler()
        scaled = scaler.fit_transform(X)
        model = KMeans(n_clusters=2, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)
        score = silhouette_score(scaled, labels) if len(set(labels)) > 1 else np.nan
        centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)
        counts = pd.Series(labels).value_counts().sort_index().rename("Count").to_frame()
        result = {"model": model, "cluster_counts": counts, "cluster_centers": centers, "silhouette": score}
        analysis = {
            "type": "Unsupervised Clustering",
            "purpose": "تقسيم سجلات الأداء إلى مجموعات متشابهة دون استخدام System_Lag_Status أثناء التجميع.",
            "method": "StandardScaler + K-Means، مع k=2 وrandom_state=42.",
            "result": f"تم تكوين مجموعتين، وSilhouette Score = {score:.3f}.",
        }
        return result, analysis

    def _linear(self):
        X, y = self.state.data[FEATURES], self.state.data[TARGET]
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
        model = LinearRegression()
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        mse = mean_squared_error(yte, pred)
        result = {
            "model": model,
            "MAE": mean_absolute_error(yte, pred),
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
            "R2": r2_score(yte, pred),
            "coefficients": pd.DataFrame({"Feature": FEATURES, "Coefficient": model.coef_})
                .sort_values("Coefficient", ascending=False),
        }
        analysis = {
            "type": "Supervised Regression",
            "purpose": "تقدير System_Lag_Status من مؤشرات الأداء باستخدام علاقة خطية.",
            "method": "Simple Linear Regression باستخدام جميع المتغيرات الرقمية المتاحة كمدخلات.",
            "result": f"R² = {result['R2']:.3f}، RMSE = {result['RMSE']:.3f}، MAE = {result['MAE']:.3f}.",
        }
        return result, analysis

    def evaluate(self) -> dict:
        result = self.train()
        if not result["ok"]:
            return result

        rows, matrices, reports = {}, {}, {}
        analyses = {}

        for name, model in self.state.models.items():
            pred = model.predict(self.state.X_test)
            precision, recall, f1, _ = precision_recall_fscore_support(
                self.state.y_test, pred, average="weighted", zero_division=0
            )
            labels = sorted(pd.unique(pd.concat([self.state.y_test, pd.Series(pred)])))
            row = {
                "Algorithm": name, "Type": "Classification",
                "Accuracy": accuracy_score(self.state.y_test, pred),
                "Precision": precision, "Recall": recall, "F1-score": f1,
            }
            matrices[name] = pd.DataFrame(
                confusion_matrix(self.state.y_test, pred, labels=labels),
                index=[f"Actual {x}" for x in labels],
                columns=[f"Predicted {x}" for x in labels],
            )
            reports[name] = classification_report(
                self.state.y_test, pred, output_dict=True, zero_division=0
            )
            try:
                row["ROC-AUC"] = roc_auc_score(
                    self.state.y_test, model.predict_proba(self.state.X_test)[:, 1]
                )
            except Exception:
                row["ROC-AUC"] = np.nan
            rows[name] = row

        apriori_rules, apriori_analysis = self._apriori()
        km, km_analysis = self._kmeans()
        lr, lr_analysis = self._linear()

        rows["Apriori"] = {
            "Algorithm": "Apriori", "Type": "Association Rules",
            "Primary Score": float(apriori_rules["Lift"].max()) if not apriori_rules.empty else np.nan,
            "Rules": len(apriori_rules),
        }
        rows["K-Means"] = {
            "Algorithm": "K-Means", "Type": "Clustering",
            "Primary Score": km["silhouette"], "Silhouette": km["silhouette"],
        }
        rows["Simple Linear Regression"] = {
            "Algorithm": "Simple Linear Regression", "Type": "Regression",
            "Primary Score": lr["R2"], "MAE": lr["MAE"], "MSE": lr["MSE"],
            "RMSE": lr["RMSE"], "R2": lr["R2"],
        }

        analyses["Decision Tree"] = {
            "type": "Supervised Classification",
            "purpose": "تصنيف System_Lag_Status إلى الفئات الموجودة.",
            "method": "Decision Tree Classifier، max_depth=5، مع موازنة بيانات التدريب.",
            "result": f"Accuracy = {rows['Decision Tree']['Accuracy']:.3f}، F1 = {rows['Decision Tree']['F1-score']:.3f}.",
        }
        analyses["Naive Bayes"] = {
            "type": "Supervised Classification",
            "purpose": "تصنيف System_Lag_Status باستخدام الاحتمالات مع افتراض استقلال الخصائص.",
            "method": "Gaussian Naive Bayes مع موازنة بيانات التدريب.",
            "result": f"Accuracy = {rows['Naive Bayes']['Accuracy']:.3f}، F1 = {rows['Naive Bayes']['F1-score']:.3f}.",
        }
        analyses.update({"Apriori": apriori_analysis, "K-Means": km_analysis,
                         "Simple Linear Regression": lr_analysis})

        self.state.metrics = pd.DataFrame.from_dict(rows, orient="index")
        self.state.confusion_matrices = matrices
        self.state.reports = reports
        self.state.algorithm_analysis = analyses
        self.state.apriori_rules = apriori_rules
        self.state.kmeans = km
        self.state.linear_regression = lr
        self.state.last_task = "evaluate"
        return {
            "ok": True, "metrics": self.state.metrics,
            "confusion_matrices": matrices, "reports": reports,
            "algorithm_analysis": analyses, "apriori_rules": apriori_rules,
            "kmeans": km, "linear_regression": lr,
        }

    def compare(self) -> dict:
        result = self.evaluate()
        if not result["ok"]:
            return result
        table = result["metrics"].copy()
        classification = table.loc[table["Type"] == "Classification", "Accuracy"].dropna()
        best_classification = classification.idxmax() if not classification.empty else ""
        self.state.last_task = "compare"
        return {
            **result, "metrics": table, "best": best_classification,
            "comparison_note": "المقارنة تعرض الخوارزميات الخمس، مع استخدام المقياس المناسب لكل نوع.",
        }

    def full_analysis(self) -> dict:
        processed = self.preprocess()
        if not processed["ok"]:
            return processed
        compared = self.compare()
        if not compared["ok"]:
            return compared
        return {"ok": True, "preprocess": processed, **compared}


class OutputGenerator:
    @staticmethod
    def help_text() -> str:
        return (
            "اطلب: تحليل البيانات كاملة، تقييم، مقارنة، أو تقرير. "
            "سيتم دائمًا تحليل الخوارزميات الخمس: Apriori، Decision Tree، "
            "Naive Bayes، K-Means، Simple Linear Regression."
        )

    def answer_question(self, question: str, state: AgentState) -> str:
        text = question.lower()
        if any(x in text for x in ("مرحبا", "اهلا", "hello", "hi")):
            return "مرحبًا! " + self.help_text()
        if any(x in text for x in ("الخوارزميات", "algorithms", "models", "النماذج")):
            return "الخوارزميات الخمس هي: **Apriori، Decision Tree، Naive Bayes، K-Means، Simple Linear Regression**."
        if any(x in text for x in ("المشروع", "project", "فكره")):
            return "المشروع يحلل أداء اللابتوب من تسعة مؤشرات ويستخدم الخوارزميات الخمس المطلوبة."
        if any(x in text for x in ("سجل", "سجلات", "records", "rows", "كم عدد")):
            return f"البيانات المحمّلة تحتوي حاليًا على {len(state.data):,} سجلًا." if state.data is not None else "لم أحمّل البيانات بعد."
        if any(x in text for x in ("متغير", "ميز", "features", "signals")):
            return "يستخدم المشروع تسعة مؤشرات: CPU، RAM، Browser Tabs، Background Apps، Heavy Software، Operating Hours، Charging، Cooling Pad، Room Temperature."
        if any(x in text for x in ("افضل", "أفضل", "دقه", "دقة", "accuracy", "best")):
            if state.metrics is not None:
                cls = state.metrics.loc[state.metrics["Type"] == "Classification", "Accuracy"].dropna()
                if not cls.empty:
                    best = cls.idxmax()
                    return f"أفضل خوارزمية تصنيف حاليًا هي {best} بدقة {cls.loc[best]:.2%}."
            return "اكتب «حلل البيانات كاملة» أولًا."
        return "لم أفهم الطلب بدقة. " + self.help_text()

    @staticmethod
    def report(metrics, analyses, best) -> str:
        lines = [
            "## التقرير الكامل — الخوارزميات الخمس",
            "",
            f"أفضل نموذج تصنيف: **{best or 'غير محدد'}**",
            "",
        ]
        for name in ["Apriori", "Decision Tree", "Naive Bayes", "K-Means", "Simple Linear Regression"]:
            if name not in metrics.index:
                continue
            row, a = metrics.loc[name], analyses.get(name, {})
            lines += [f"### {name}", f"- النوع: {row.get('Type', a.get('type', '—'))}",
                      f"- الهدف: {a.get('purpose', '—')}", f"- المنهج: {a.get('method', '—')}",
                      f"- النتيجة: {a.get('result', '—')}"]
            if name in ("Decision Tree", "Naive Bayes"):
                lines.append(
                    f"- Accuracy: {row.get('Accuracy', np.nan):.2%} | Precision: {row.get('Precision', np.nan):.2%} | "
                    f"Recall: {row.get('Recall', np.nan):.2%} | F1: {row.get('F1-score', np.nan):.2%}"
                )
            elif name == "Apriori":
                lines.append(f"- Rules: {int(row.get('Rules', 0))} | Max Lift: {row.get('Primary Score', np.nan):.3f}")
            elif name == "K-Means":
                lines.append(f"- Silhouette Score: {row.get('Silhouette', np.nan):.3f}")
            else:
                lines.append(
                    f"- MAE: {row.get('MAE', np.nan):.3f} | MSE: {row.get('MSE', np.nan):.3f} | "
                    f"RMSE: {row.get('RMSE', np.nan):.3f} | R²: {row.get('R2', np.nan):.3f}"
                )
            lines.append("")
        return "\n".join(lines)


class LaptopPerformanceAgent:
    def __init__(self, data_file: str | Path):
        self.input_handler = InputHandler()
        self.parser = CommandParser()
        self.state = AgentState()
        self.executor = TaskExecutor(data_file, self.state)
        self.output_generator = OutputGenerator()

    def run(self, user_input: str) -> dict:
        try:
            command = self.input_handler.receive(user_input)
            task = self.parser.parse(command)
            if task == "help":
                return {"ok": True, "task": task, "message": self.output_generator.help_text()}
            if task == "question":
                return {"ok": True, "task": task, "message": self.output_generator.answer_question(command, self.state)}

            if task == "explore":
                result, message = self.executor.explore(), "تم تحميل البيانات واستكشافها."
            elif task == "preprocess":
                result, message = self.executor.preprocess(), "اكتملت المعالجة المسبقة."
            elif task == "train":
                result, message = self.executor.train(), "تم تدريب نماذج التصنيف."
            elif task == "evaluate":
                result, message = self.executor.evaluate(), "تم تقييم الخوارزميات الخمس."
            elif task == "compare":
                result = self.executor.compare()
                message = "اكتملت المقارنة لجميع الخوارزميات الخمس."
            elif task == "full_analysis":
                result = self.executor.full_analysis()
                message = "اكتمل التحليل الكامل للخوارزميات الخمس: Apriori، Decision Tree، Naive Bayes، K-Means، Simple Linear Regression."
            elif task == "report":
                result = self.executor.compare()
                message = self.output_generator.report(
                    result["metrics"], result["algorithm_analysis"], result["best"]
                ) if result.get("ok") else result.get("message", "تعذر إنشاء التقرير.")
            elif task == "chart":
                result = self.executor.compare()
                message = "تم تجهيز بيانات الرسم والمقارنة للخوارزميات الخمس."
            else:
                return {"ok": False, "task": task, "message": "لا توجد مهمة مطابقة."}

            if result.get("ok"):
                result["message"] = message
            return {"task": task, **result}
        except Exception as exc:
            return {"ok": False, "task": "error", "message": f"تعذر تنفيذ الطلب بأمان: {exc}"}
