import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

os.makedirs("graficos", exist_ok=True)

df = pd.read_csv("dados_tratados.csv")

classes = ["G4", "Meio", "Z4"]
cores = {"G4": "#2e7d32", "Meio": "#1976d2", "Z4": "#c62828"}

# Sem pontos e posicao para nao vazar a resposta para o modelo
atributos = [
    "vitorias",
    "empates",
    "derrotas",
    "gols_pro",
    "gols_contra",
    "saldo_gols",
    "trocas_tecnico",
    "divisao_serie_a",
]

X = df[atributos]
y = df["zona_final"]

# ---------------------------------------------------------
# 1. Graficos exploratorios
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

medias_gols = df.groupby("zona_final")[["gols_pro", "gols_contra"]].mean().reindex(classes)
pos_x = np.arange(len(classes))
largura = 0.35

axes[0].bar(pos_x - largura / 2, medias_gols["gols_pro"], width=largura, label="Gols Pró (GP)", color="#2e7d32")
axes[0].bar(pos_x + largura / 2, medias_gols["gols_contra"], width=largura, label="Gols Contra (GC)", color="#c62828")
axes[0].set_xticks(pos_x)
axes[0].set_xticklabels(classes)
axes[0].set_ylabel("Média por temporada")
axes[0].set_title("Ataque x Defesa por Zona Final")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)

medias_trocas = df.groupby("zona_final")["trocas_tecnico"].mean().reindex(classes)
barras = axes[1].bar(classes, medias_trocas.values, color=[cores[c] for c in classes])
for b in barras:
    h = b.get_height()
    axes[1].text(b.get_x() + b.get_width() / 2, h + 0.04, f"{h:.2f}", ha="center", fontweight="bold")
axes[1].set_ylabel("Média de trocas por temporada")
axes[1].set_title("Trocas de Técnico por Zona Final")
axes[1].set_ylim(0, max(medias_trocas.values) * 1.2)
axes[1].grid(axis="y", alpha=0.3)

for z in classes:
    sub = df[df["zona_final"] == z]
    axes[2].scatter(sub["gols_pro"], sub["gols_contra"], label=z, alpha=0.65, s=28, color=cores[z])
axes[2].set_xlabel("Gols Pró (GP)")
axes[2].set_ylabel("Gols Contra (GC)")
axes[2].set_title("Dispersão: Gols Pró x Gols Contra")
axes[2].legend(title="Zona")
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("graficos/01_analise_exploratoria.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 2. Testando hiperparametros (para evitar overfitting)
# ---------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

profundidades = list(range(1, 13))
dt_treino = []
dt_val = []

for d in profundidades:
    arvore_tmp = DecisionTreeClassifier(criterion="entropy", max_depth=d, random_state=42)
    res = cross_validate(arvore_tmp, X, y, cv=cv, scoring="accuracy", return_train_score=True)
    dt_treino.append(res["train_score"].mean())
    dt_val.append(res["test_score"].mean())

melhor_depth = profundidades[int(np.argmax(dt_val))]

lista_k = [1, 3, 5, 7, 9, 11, 13, 15, 17]
knn_treino = []
knn_val = []

for k in lista_k:
    pipe_tmp = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k)),
    ])
    res = cross_validate(pipe_tmp, X, y, cv=cv, scoring="accuracy", return_train_score=True)
    knn_treino.append(res["train_score"].mean())
    knn_val.append(res["test_score"].mean())

melhor_k = lista_k[int(np.argmax(knn_val))]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

axes[0].plot(profundidades, dt_treino, marker="o", label="Treino", color="#1976d2")
axes[0].plot(profundidades, dt_val, marker="s", label="Validação Cruzada (5-fold)", color="#2e7d32")
axes[0].axvline(melhor_depth, color="#c62828", linestyle="--", label=f"Melhor max_depth = {melhor_depth}")
axes[0].set_xlabel("Profundidade máxima (max_depth)")
axes[0].set_ylabel("Acurácia")
axes[0].set_title("Árvore de Decisão: Subajuste x Sobreajuste")
axes[0].set_xticks(profundidades)
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(lista_k, knn_treino, marker="o", label="Treino", color="#1976d2")
axes[1].plot(lista_k, knn_val, marker="s", label="Validação Cruzada (5-fold)", color="#2e7d32")
axes[1].axvline(melhor_k, color="#c62828", linestyle="--", label=f"Melhor K = {melhor_k}")
axes[1].set_xlabel("Número de vizinhos (K)")
axes[1].set_ylabel("Acurácia")
axes[1].set_title("KNN: Sensibilidade ao parâmetro K")
axes[1].set_xticks(lista_k)
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("graficos/02_ajuste_hiperparametros.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 3. Treinamento e avaliacao dos modelos finais
# ---------------------------------------------------------
modelo_arvore = DecisionTreeClassifier(criterion="entropy", max_depth=melhor_depth, random_state=42)
modelo_knn = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=melhor_k)),
])

# Validacao cruzada (5 folds)
pred_cv_arvore = cross_val_predict(modelo_arvore, X, y, cv=cv)
pred_cv_knn = cross_val_predict(modelo_knn, X, y, cv=cv)

acc_cv_arvore = accuracy_score(y, pred_cv_arvore)
prec_cv_arvore = precision_score(y, pred_cv_arvore, average="macro", zero_division=0)
rec_cv_arvore = recall_score(y, pred_cv_arvore, average="macro", zero_division=0)
f1_cv_arvore = f1_score(y, pred_cv_arvore, average="macro", zero_division=0)

acc_cv_knn = accuracy_score(y, pred_cv_knn)
prec_cv_knn = precision_score(y, pred_cv_knn, average="macro", zero_division=0)
rec_cv_knn = recall_score(y, pred_cv_knn, average="macro", zero_division=0)
f1_cv_knn = f1_score(y, pred_cv_knn, average="macro", zero_division=0)

# Divisao simples Treino (80%) e Teste (20%)
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
modelo_arvore.fit(X_treino, y_treino)
modelo_knn.fit(X_treino, y_treino)

pred_teste_arvore = modelo_arvore.predict(X_teste)
pred_teste_knn = modelo_knn.predict(X_teste)

acc_t_arvore = accuracy_score(y_teste, pred_teste_arvore)
prec_t_arvore = precision_score(y_teste, pred_teste_arvore, average="macro", zero_division=0)
rec_t_arvore = recall_score(y_teste, pred_teste_arvore, average="macro", zero_division=0)
f1_t_arvore = f1_score(y_teste, pred_teste_arvore, average="macro", zero_division=0)

acc_t_knn = accuracy_score(y_teste, pred_teste_knn)
prec_t_knn = precision_score(y_teste, pred_teste_knn, average="macro", zero_division=0)
rec_t_knn = recall_score(y_teste, pred_teste_knn, average="macro", zero_division=0)
f1_t_knn = f1_score(y_teste, pred_teste_knn, average="macro", zero_division=0)

# Grafico da Arvore (3 primeiros niveis para ficar legivel)
fig, ax = plt.subplots(figsize=(18, 9))
plot_tree(
    modelo_arvore,
    max_depth=3,
    feature_names=atributos,
    class_names=sorted(y.unique()),
    filled=True,
    rounded=True,
    fontsize=10,
    ax=ax,
)
ax.set_title(
    f"Árvore de Decisão (Entropia — 3 primeiros níveis; modelo completo max_depth={melhor_depth})",
    fontsize=13,
)
plt.tight_layout()
plt.savefig("graficos/03_arvore_decisao.png", dpi=150)
plt.close()

# Matrizes de Confusao
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

cm_arvore = confusion_matrix(y, pred_cv_arvore, labels=classes)
ConfusionMatrixDisplay(confusion_matrix=cm_arvore, display_labels=classes).plot(
    ax=axes[0], cmap="Blues", colorbar=False
)
axes[0].set_title(f"Matriz de Confusão (CV 5-fold)\nÁrvore de Decisão (depth={melhor_depth})")
axes[0].set_xlabel("Classe Predita")
axes[0].set_ylabel("Classe Real")

cm_knn = confusion_matrix(y, pred_cv_knn, labels=classes)
ConfusionMatrixDisplay(confusion_matrix=cm_knn, display_labels=classes).plot(
    ax=axes[1], cmap="Blues", colorbar=False
)
axes[1].set_title(f"Matriz de Confusão (CV 5-fold)\nKNN (K={melhor_k}, padronizado)")
axes[1].set_xlabel("Classe Predita")
axes[1].set_ylabel("Classe Real")

plt.tight_layout()
plt.savefig("graficos/04_matrizes_confusao.png", dpi=150)
plt.close()

# Comparacao das metricas em barras
nomes_metricas = ["Acurácia", "Precisão (Macro)", "Revocação (Macro)", "F1-Score (Macro)"]
vals_arvore = [acc_cv_arvore * 100, prec_cv_arvore * 100, rec_cv_arvore * 100, f1_cv_arvore * 100]
vals_knn = [acc_cv_knn * 100, prec_cv_knn * 100, rec_cv_knn * 100, f1_cv_knn * 100]

pos_x = np.arange(len(nomes_metricas))
fig, ax = plt.subplots(figsize=(9.5, 5))
b1 = ax.bar(pos_x - largura / 2, vals_arvore, width=largura, label=f"Árvore de Decisão (depth={melhor_depth})", color="#2e7d32")
b2 = ax.bar(pos_x + largura / 2, vals_knn, width=largura, label=f"KNN (K={melhor_k})", color="#1976d2")

for barra in list(b1) + list(b2):
    h = barra.get_height()
    ax.text(barra.get_x() + barra.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold")

ax.set_xticks(pos_x)
ax.set_xticklabels(nomes_metricas)
ax.set_ylim(0, 105)
ax.set_ylabel("Desempenho (%)")
ax.set_title("Comparação de Desempenho (Validação Cruzada 5-fold)")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("graficos/05_comparacao_modelos.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 4. Relatorio final
# ---------------------------------------------------------
importancias = pd.Series(modelo_arvore.feature_importances_, index=atributos).sort_values(ascending=False)
regras = export_text(modelo_arvore, feature_names=atributos)

linhas = [
    "=== RESULTADOS DOS MODELOS DE CLASSIFICAÇÃO ===",
    f"Total de registros: {len(df)} | Atributos usados: {atributos}",
    f"Melhores hiperparâmetros (via 5-fold CV): max_depth={melhor_depth} (Árvore) | K={melhor_k} (KNN)",
    "",
    "--- Validação Cruzada Estratificada (5 folds, 800 registros) ---",
    f"Árvore de Decisão: Acurácia: {acc_cv_arvore:.4f} | Precisão (Macro): {prec_cv_arvore:.4f} | Revocação (Macro): {rec_cv_arvore:.4f} | F1-Score (Macro): {f1_cv_arvore:.4f}",
    f"KNN:               Acurácia: {acc_cv_knn:.4f} | Precisão (Macro): {prec_cv_knn:.4f} | Revocação (Macro): {rec_cv_knn:.4f} | F1-Score (Macro): {f1_cv_knn:.4f}",
    "",
    "Relatório por classe (CV 5-fold) - Árvore de Decisão:",
    classification_report(y, pred_cv_arvore, labels=classes, digits=4),
    "Relatório por classe (CV 5-fold) - KNN:",
    classification_report(y, pred_cv_knn, labels=classes, digits=4),
    "--- Divisão Treino/Teste (80% treino / 20% teste = 160 registros) ---",
    f"Árvore de Decisão: Acurácia: {acc_t_arvore:.4f} | Precisão (Macro): {prec_t_arvore:.4f} | Revocação (Macro): {rec_t_arvore:.4f} | F1-Score (Macro): {f1_t_arvore:.4f}",
    f"KNN:               Acurácia: {acc_t_knn:.4f} | Precisão (Macro): {prec_t_knn:.4f} | Revocação (Macro): {rec_t_knn:.4f} | F1-Score (Macro): {f1_t_knn:.4f}",
    "",
    "--- Importância dos Atributos (Árvore de Decisão) ---",
    importancias.round(4).to_string(),
    "",
    "--- Regras aprendidas pela Árvore de Decisão ---",
    regras,
]

texto_relatorio = "\n".join(linhas)
print(texto_relatorio)

with open("resultados_metricas.txt", "w", encoding="utf-8") as f:
    f.write(texto_relatorio)

print("\nGráficos salvos em graficos/ e relatório em resultados_metricas.txt.")
