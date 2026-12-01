import re
import time
from urllib.parse import unquote, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://pt.wikipedia.org"
SEEDS = [
    "https://pt.wikipedia.org/wiki/Campeonato_Brasileiro_de_Futebol_de_2025_-_S%C3%A9rie_A",
    "https://pt.wikipedia.org/wiki/Campeonato_Brasileiro_de_Futebol_de_2025_-_S%C3%A9rie_B",
]
HEADERS = {
    "User-Agent": "TrabalhoCienciaDeDadosIFSP/1.0 (uso academico; python-requests)"
}

ANO_MIN = 2006
ANO_MAX = 2025
MAX_PAGINAS = 50
PAUSA = 0.5

padrao_url = re.compile(
    r"^/wiki/Campeonato_Brasileiro_de_Futebol_de_(\d{4})_-_S(?:%C3%A9|é)rie_([AB])$",
    re.IGNORECASE,
)


def normalizar_cabecalho(texto):
    t = texto.strip().lower()
    t = re.sub(r"\s+", " ", t)
    if t.startswith("pos"):
        return "pos"
    if t.startswith("equipe") or t.startswith("time") or t.startswith("clube"):
        return "equipe"
    if t in ("pts", "p", "pontos"):
        return "pts"
    if t in ("j", "v", "e", "d", "gp", "gc", "sg"):
        return t
    if t == "%":
        return "aproveitamento_bruto"
    if "classifica" in t or "rebaixamento" in t or "descenso" in t:
        return "situacao_bruta"
    return t


def limpar_chave_time(nome):
    n = re.sub(r"\([^)]*\)", "", nome).strip().lower()
    n = re.sub(r"\[[^\]]*\]", "", n).strip()
    apelidos = {
        "athletico paranaense": "athletico-pr",
        "atlético paranaense": "atlético-pr",
        "atlético goianiense": "atlético-go",
        "atlético mineiro": "atlético-mg",
        "américa mineiro": "américa-mg",
        "red bull bragantino": "rb bragantino",
        "vasco da gama": "vasco",
    }
    return apelidos.get(n, n)


def extrair_classificacao(soup, ano, divisao, url):
    for tabela in soup.select("table.wikitable"):
        linhas = tabela.select("tr")
        if len(linhas) < 18:
            continue

        cabecalhos = []
        for cel in linhas[0].select("th, td"):
            cabecalhos.append(normalizar_cabecalho(cel.get_text(" ", strip=True)))

        colunas_necessarias = ["pos", "equipe", "pts", "j", "v", "e", "d", "gp", "gc", "sg"]
        tem_todas = True
        for col in colunas_necessarias:
            if col not in cabecalhos:
                tem_todas = False
                break
        if not tem_todas:
            continue

        indice = {}
        for i, nome in enumerate(cabecalhos):
            if nome not in indice:
                indice[nome] = i

        dados_pagina = []
        for tr in linhas[1:]:
            celulas = [c.get_text(" ", strip=True) for c in tr.select("th, td")]
            if len(celulas) < len(colunas_necessarias):
                continue

            pos_texto = celulas[indice["pos"]]
            if not re.search(r"\d", pos_texto):
                continue

            aprov = ""
            if "aproveitamento_bruto" in indice and indice["aproveitamento_bruto"] < len(celulas):
                aprov = celulas[indice["aproveitamento_bruto"]]

            situacao = ""
            if "situacao_bruta" in indice and indice["situacao_bruta"] < len(celulas):
                situacao = celulas[indice["situacao_bruta"]]

            dados_pagina.append({
                "ano": ano,
                "divisao": divisao,
                "pos_bruta": celulas[indice["pos"]],
                "equipe_bruta": celulas[indice["equipe"]],
                "pts_bruto": celulas[indice["pts"]],
                "jogos_bruto": celulas[indice["j"]],
                "vitorias_bruto": celulas[indice["v"]],
                "empates_bruto": celulas[indice["e"]],
                "derrotas_bruto": celulas[indice["d"]],
                "gp_bruto": celulas[indice["gp"]],
                "gc_bruto": celulas[indice["gc"]],
                "sg_bruto": celulas[indice["sg"]],
                "aproveitamento_bruto": aprov,
                "situacao_bruta": situacao,
                "url_fonte": unquote(url),
            })

        if len(dados_pagina) >= 18:
            return dados_pagina

    return []


def extrair_trocas_tecnico(soup):
    contagem = {}
    for tabela in soup.select("table.wikitable"):
        linhas = tabela.select("tr")
        if len(linhas) < 2:
            continue

        cab = [c.get_text(" ", strip=True).lower() for c in linhas[0].select("th, td")]
        if "antecessor" in cab and "sucessor" in cab:
            idx_clube = 0
            for i, nome in enumerate(cab):
                if "clube" in nome or "equipe" in nome or "time" in nome:
                    idx_clube = i
                    break

            for tr in linhas[1:]:
                celulas = [c.get_text(" ", strip=True) for c in tr.select("th, td")]
                if len(celulas) > idx_clube:
                    clube = celulas[idx_clube].strip()
                    if clube != "":
                        chave = limpar_chave_time(clube)
                        contagem[chave] = contagem.get(chave, 0) + 1
            break

    return contagem


# 1. Verifica o robots.txt antes de iniciar o crawler
r_robots = requests.get(urljoin(BASE_URL, "/robots.txt"), headers=HEADERS, timeout=15)
r_robots.raise_for_status()
rp = RobotFileParser()
rp.parse(r_robots.text.splitlines())
print("robots.txt verificado.")

# 2. Fila de URLs e conjunto de paginas ja visitadas
fila = list(SEEDS)
visitadas = set()
registros = []

while len(fila) > 0 and len(visitadas) < MAX_PAGINAS:
    atual = fila.pop(0)
    atual_limpa = unquote(atual)

    if atual_limpa in visitadas:
        continue

    if not rp.can_fetch(HEADERS["User-Agent"], atual):
        print("Bloqueado pelo robots.txt:", atual_limpa)
        visitadas.add(atual_limpa)
        continue

    try:
        resp = requests.get(atual, headers=HEADERS, timeout=20)
        resp.raise_for_status()
    except Exception as erro:
        print("Erro ao acessar", atual_limpa, ":", erro)
        visitadas.add(atual_limpa)
        continue

    visitadas.add(atual_limpa)
    soup = BeautifulSoup(resp.text, "html.parser")

    caminho_resp = unquote(urlparse(resp.url).path)
    m = padrao_url.match(caminho_resp)
    if not m:
        m = padrao_url.match(unquote(urlparse(atual).path))

    if m:
        ano = int(m.group(1))
        divisao = "Série " + m.group(2).upper()

        times_pagina = extrair_classificacao(soup, ano, divisao, resp.url)
        trocas = extrair_trocas_tecnico(soup)

        for item in times_pagina:
            if len(trocas) > 0:
                chave = limpar_chave_time(item["equipe_bruta"])
                item["trocas_tecnico_bruto"] = trocas.get(chave, 0)
            else:
                item["trocas_tecnico_bruto"] = ""
            registros.append(item)

        print(f"[OK] {divisao} {ano}: {len(times_pagina)} times (visitadas: {len(visitadas)})")

    # Procura links para outras edicoes (2006 a 2025)
    for link in soup.select("a[href]"):
        href = link["href"].split("#")[0]
        caminho = unquote(urlparse(urljoin(BASE_URL, href)).path)
        m_link = padrao_url.match(caminho)
        if m_link:
            ano_link = int(m_link.group(1))
            if ANO_MIN <= ano_link <= ANO_MAX:
                proximo = urljoin(BASE_URL, caminho)
                proximo_limpo = unquote(proximo)
                ja_na_fila = any(unquote(u) == proximo_limpo for u in fila)
                if proximo_limpo not in visitadas and not ja_na_fila:
                    fila.append(proximo)

    time.sleep(PAUSA)

# 3. Salva os dados brutos em CSV
df = pd.DataFrame(registros)
print("\nTotal coletado:", df.shape)
print(df.groupby("divisao")["ano"].nunique())
df.to_csv("dados_brutos.csv", index=False, encoding="utf-8-sig")
print("Arquivo dados_brutos.csv salvo com sucesso.")
