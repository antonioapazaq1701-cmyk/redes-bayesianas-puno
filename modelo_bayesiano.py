import argparse
import csv
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean


def text(value):
    return unicodedata.normalize("NFKD", value.upper().strip()).encode("ascii", "ignore").decode()


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except ValueError:
        return None


def obra(row):
    avance = number(row["avance_pct"])
    if avance is None or not 0 <= avance < 100:
        return None
    modalidad = text(row["modalidad"])
    modalidad = {"CONTRATA": "Contrata", "ADMINISTRACION DIRECTA": "Directa"}.get(modalidad, "Otra")
    tipo = text(row["tipo_obra"])
    sector = "Transporte" if "TRANSPORTE" in tipo else "Otros sectores"
    code = re.match(r"^(\d+)", row["causal"].strip())
    causa = "Financiamiento" if code and code[1] == "10" else "Otra causal"
    if not code:
        causa = "Sin código"
    return (int(avance < 50), modalidad, sector, causa)


def articulo(row):
    percentile = number(row["percentil"])
    autores = number(row["autores"])
    if percentile is None or not 0 <= percentile <= 1 or not autores or row["truncado"] == "1":
        return None
    if row["instituciones_externas"]:
        paises = set(row["paises_externos"].split("|")) - {""}
        if paises - {"PE", "?"}:
            colaboracion = "Internacional"
        elif paises == {"PE"}:
            colaboracion = "Nacional registrada"
        else:
            return None
    elif row["firmas_con_afiliacion"] == row["firmas"] and int(row["firmas"]) == autores:
        colaboracion = "Solo UNA Puno"
    else:
        return None
    area = {
        "Health Sciences": "Salud", "Life Sciences": "Vida",
        "Physical Sciences": "Físicas", "Social Sciences": "Sociales",
    }.get(row["dominio"], "Sin dominio")
    equipo = "Hasta 3" if autores <= 3 else "4 o más"
    return (int(percentile >= 0.95), colaboracion, equipo, area)


class RedBayesiana:
    def __init__(self, datos, estados, padres):
        self.estados = estados
        self.padres = padres
        self.tablas = [defaultdict(Counter) for _ in estados]
        for fila in datos:
            for i, indices in enumerate(padres):
                evidencia = tuple(fila[j] for j in indices)
                self.tablas[i][evidencia][fila[i]] += 1

    def probabilidad(self, evidencia):
        candidatos = [
            (evidencia[i],) if i in evidencia else opciones
            for i, opciones in enumerate(self.estados)
        ]
        total = positivo = 0
        for fila in product(*candidatos):
            conjunta = 1
            for i, indices in enumerate(self.padres):
                conteos = self.tablas[i].get(tuple(fila[j] for j in indices), {})
                conjunta *= (conteos.get(fila[i], 0) + 1) / (sum(conteos.values()) + len(self.estados[i]))
            total += conjunta
            if fila[0] == 1:
                positivo += conjunta
        return positivo / total


def evaluar(pares, referencia):
    y, pred = zip(*pares)
    unos = [p for target, p in pares if target]
    ceros = [p for target, p in pares if not target]
    auc = mean((a > b) + .5 * (a == b) for a in unos for b in ceros) if unos and ceros else None
    return dict(n=len(y), positivos=sum(y), auc=auc,
                brier=mean((a - b) ** 2 for a, b in pares),
                brier_base=mean((a - b) ** 2 for a, b in zip(y, referencia)))


def main():
    p = argparse.ArgumentParser(description="Ajusta y evalúa una red bayesiana discreta.")
    p.add_argument("estudio", choices=("obras", "colaboracion"))
    p.add_argument("csv", type=Path, help="Ruta al CSV del estudio")
    args = p.parse_args()
    obras = args.estudio == "obras"
    preparar = obra if obras else articulo
    estados = (
        ((0, 1), ("Contrata", "Directa", "Otra"), ("Transporte", "Otros sectores"),
         ("Financiamiento", "Otra causal", "Sin código")) if obras else
        ((0, 1), ("Solo UNA Puno", "Nacional registrada", "Internacional"), ("Hasta 3", "4 o más"),
         ("Salud", "Vida", "Físicas", "Sociales", "Sin dominio"))
    )
    padres = ((), (0, 2), (0,), (0,)) if obras else ((), (0,), (0, 1), (0,))
    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        crudo = list(csv.DictReader(stream))
    datos = []
    for fila in crudo:
        registro = preparar(fila)
        if registro is not None:
            datos.append((registro, int(fila["anio"]) if not obras else None))
    filas = [a for a, _ in datos]
    if obras:
        cortes = [[] for _ in range(5)]
        aleatorio = random.Random(42)
        for clase in (0, 1):
            grupo = [i for i, fila in enumerate(filas) if fila[0] == clase]
            aleatorio.shuffle(grupo)
            for j, i in enumerate(grupo):
                cortes[j % len(cortes)].append(i)
    else:
        cortes = [[i for i, (_, anio) in enumerate(datos) if anio >= 2021]]

    pares, referencia = [], []
    n_entrenamiento = []
    for corte in cortes:
        test = set(corte)
        train = [fila for i, fila in enumerate(filas) if i not in test]
        modelo = RedBayesiana(train, estados, padres)
        n_entrenamiento.append(len(train))
        for i in corte:
            target, *features = filas[i]
            pares.append((target, modelo.probabilidad(dict(enumerate(features, start=1)))))
            referencia.append(modelo.probabilidad({}))

    modelo = RedBayesiana(filas, estados, padres)
    consultas = (
        [("Financiamiento", {3: "Financiamiento"}), ("Otra causal", {3: "Otra causal"}),
         ("Transporte por contrata", {1: "Contrata", 2: "Transporte"}),
         ("Transporte por administración directa", {1: "Directa", 2: "Transporte"})] if obras else
        [(estado, {1: estado}) for estado in estados[1]]
    )
    resumen = []
    for nombre, evidencia in consultas:
        casos = [fila for fila in filas if all(fila[i] == estado for i, estado in evidencia.items())]
        resumen.append(dict(escenario=nombre, n=len(casos), positivos=sum(fila[0] for fila in casos),
                            probabilidad=modelo.probabilidad(evidencia)))
    print(json.dumps(dict(original=len(crudo), utilizados=len(filas), excluidos=len(crudo) - len(filas),
                          positivos=sum(fila[0] for fila in filas), prior=modelo.probabilidad({}),
                          entrenamiento=n_entrenamiento, evaluacion=evaluar(pares, referencia),
                          escenarios=resumen), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

