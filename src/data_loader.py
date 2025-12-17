import pandas as pd
import numpy as np

def load_data(csv_path):
    # 1. Cargar
    df = pd.read_csv(csv_path, encoding="latin-1", sep=";", decimal=",")
    
    # 2. Identificar numéricas
    cols_num = [c for c in df.columns if c != "Fecha"]
    
    # 3. Limpiar y convertir
    for c in cols_num:
        df[c] = (
            df[c].astype(str)
            .str.strip()
            .str.replace(",", ".", regex=False)
        )
        df[c] = pd.to_numeric(df[c], errors="coerce")
    
    # 4. Mapear fechas
    mes_map = {
        "Ene": 1, "Feb": 2, "Mar": 3, "Abr": 4,
        "May": 5, "Jun": 6, "Jul": 7, "Ago": 8,
        "Sep": 9, "Oct": 10, "Nov": 11, "Dic": 12
    }
    
    try:
        mes_str = df["Fecha"].str[:3]
        anio_str = df["Fecha"].str[-2:]
        anio = anio_str.astype(int) + 2000
        mes = mes_str.map(mes_map)
        
        df["fecha_dt"] = pd.to_datetime({"year": anio, "month": mes, "day": 1})
        
        # 5. Ordenar
        df = df.sort_values("fecha_dt")
        
    except Exception as e:
        print(f"Error parseando fechas: {e}")
        # Fallback si falla
        df["fecha_dt"] = pd.date_range(start='2015-01-01', periods=len(df), freq='MS')

    # Create Spanish-formatted date string column for display
    mes_es = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
    df["fecha_es"] = df["fecha_dt"].apply(
        lambda d: f"{mes_es[d.month-1]}{d.year}"
    )

    return df