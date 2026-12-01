import re
import pandas as pd


def limpar_nome(nome):
    # Remove notas [a], (C), (R) e padroniza nomes conhecidos
    texto = str(nome)
    texto = re.sub(r"\[[^\]]*\]", "", texto)
    texto = re.sub(r"\([^)]*\)", "", texto)
    texto = re.sub(r"\s+", " ", texto).strip()

    nomes_padrao = {
        "Atlético Paranaense": "Athletico Paranaense",
        "Athletico-PR": "Athletico Paranaense",
        "Atlético-PR": "Athletico Paranaense",
        "Atlético-MG": "Atlético Mineiro",
        "Atlético-GO": "Atlético Goianiense",
        "América-MG": "América Mineiro",
        "RB Bragantino": "Red Bull Bragantino",
        "Vasco": "Vasco da Gama",
    }
    return nomes_padrao.get(texto, texto)


def extrair_numero(valor):
    # Pega o primeiro inteiro valido (evita notas coladas tipo "45 2" ou sinal unicode)
    texto = str(valor).replace("\xa0", " ").replace("−", "-").replace("–", "-")
    texto = re.sub(r"\s+", " ", texto).strip()
    achado = re.search(r"-?\s*\d+", texto)
    return int(achado.group(0).replace(" ", ""))


def definir_zona(pos):
    if pos <= 4:
        return "G4"
    elif pos >= 17:
        return "Z4"
    else:
        return "Meio"


# 1. Carrega dados brutos
df = pd.read_csv("dados_brutos.csv")
print("Dados brutos:", df.shape)

# 2. Remove duplicatas se houver
df = df.drop_duplicates(subset=["ano", "divisao", "pos_bruta", "equipe_bruta"]).copy()

# 3. Limpa textos e converte colunas numericas
df["equipe"] = df["equipe_bruta"].apply(limpar_nome)
df["posicao"] = df["pos_bruta"].apply(extrair_numero)
df["pontos"] = df["pts_bruto"].apply(extrair_numero)
df["jogos"] = df["jogos_bruto"].apply(extrair_numero)
df["vitorias"] = df["vitorias_bruto"].apply(extrair_numero)
df["empates"] = df["empates_bruto"].apply(extrair_numero)
df["derrotas"] = df["derrotas_bruto"].apply(extrair_numero)
df["gols_pro"] = df["gp_bruto"].apply(extrair_numero)
df["gols_contra"] = df["gc_bruto"].apply(extrair_numero)
df["saldo_gols"] = df["sg_bruto"].apply(extrair_numero)

# Confere se saldo_gols bate com GP - GC
erros_sg = (df["gols_pro"] - df["gols_contra"] != df["saldo_gols"]).sum()
if erros_sg > 0:
    print("Corrigindo diferencas no saldo de gols:", erros_sg)
    df["saldo_gols"] = df["gols_pro"] - df["gols_contra"]

# 4. Trata valores ausentes em trocas de tecnico usando a mediana por divisao
df["trocas_tecnico"] = pd.to_numeric(df["trocas_tecnico_bruto"], errors="coerce")
qtd_nulos = df["trocas_tecnico"].isna().sum()
print("Nulos em trocas_tecnico antes da imputacao:", qtd_nulos)

mediana_por_divisao = df.groupby("divisao")["trocas_tecnico"].transform("median")
df["trocas_tecnico"] = df["trocas_tecnico"].fillna(mediana_por_divisao).astype(int)

# 5. Cria novas colunas uteis e a classe alvo (zona_final)
df["aproveitamento_pct"] = (df["pontos"] / (df["jogos"] * 3) * 100).round(2)
df["media_gp_jogo"] = (df["gols_pro"] / df["jogos"]).round(3)
df["media_gc_jogo"] = (df["gols_contra"] / df["jogos"]).round(3)
df["divisao_serie_a"] = (df["divisao"] == "Série A").astype(int)
df["zona_final"] = df["posicao"].apply(definir_zona)

colunas = [
    "ano",
    "divisao",
    "divisao_serie_a",
    "posicao",
    "equipe",
    "pontos",
    "jogos",
    "vitorias",
    "empates",
    "derrotas",
    "gols_pro",
    "gols_contra",
    "saldo_gols",
    "media_gp_jogo",
    "media_gc_jogo",
    "aproveitamento_pct",
    "trocas_tecnico",
    "zona_final",
]

df_tratado = df[colunas].sort_values(
    ["ano", "divisao", "posicao"], ascending=[False, True, True]
).reset_index(drop=True)

print("\nNulos apos tratamento:")
print(df_tratado.isna().sum())
print("\nQuantidade por zona:")
print(df_tratado["zona_final"].value_counts())

df_tratado.to_csv("dados_tratados.csv", index=False, encoding="utf-8-sig")
print("\nArquivo dados_tratados.csv salvo:", df_tratado.shape)
