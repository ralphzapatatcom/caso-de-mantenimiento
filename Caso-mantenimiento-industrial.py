import numpy as np
import matplotlib.pyplot as plt

def optimizar_mantenimiento_avanzado(datos_falla, costo_preventivo, costo_falla):
    # 1. Parámetros Gumbel (Mínimos)
    n = len(datos_falla)
    media = np.mean(datos_falla)
    desvios = np.std(datos_falla, ddof=1)
    
    beta = (desvios * np.sqrt(6)) / np.pi
    mu = media + (0.5772 * beta)

    # 2. Funciones de Probabilidad (Gumbel)
    def cdf_falla(t):
        """Probabilidad de falla acumulada"""
        return 1 - np.exp(-np.exp((t - mu) / beta))

    def pdf_falla(t):
        """Densidad de probabilidad (probabilidad puntual de falla)"""
        z = (t - mu) / beta
        return (1/beta) * np.exp(z) * np.exp(-np.exp(z))

    # 3. Modelo de Optimización de Costos
    # El costo total esperado por unidad de tiempo es:
    # E(C) = [Cp * (1 - P(f)) + Cf * P(f)] / E[tiempo]
    
    t_espacio = np.linspace(min(datos_falla)*0.5, max(datos_falla)*1.2, 500)
    costos_esperados = []
    
    for t in t_espacio:
        p_falla = cdf_falla(t)
        # Costo ponderado: probabilidad de preventivo + probabilidad de falla catastrófica
        costo_total = (costo_preventivo * (1 - p_falla) + costo_falla * p_falla) / t
        costos_esperados.append(costo_total)

    t_optimo = t_espacio[np.argmin(costos_esperados)]
    costo_minimo = min(costos_esperados)

    # --- REPORTE EJECUTIVO ---
    print("="*55)
    print("SISTEMA DE OPTIMIZACIÓN ECONÓMICA DE MANTENIMIENTO")
    print("="*55)
    print(f"DATOS DE ENTRADA:")
    print(f" - Costo Paro Imprevisto: ${costo_falla:,}")
    print(f" - Costo Mantenimiento Programado: ${costo_preventivo:,}")
    print(f" - Ratio de severidad (Falla/Preventivo): {costo_falla/costo_preventivo:.1f}x")
    print("-" * 55)
    
    print(f"RESULTADOS DEL MODELO:")
    print(f" > Intervalo Óptimo (Horas): {t_optimo:.1f} hrs")
    print(f" > Costo Mínimo Esperado: ${costo_minimo:.2f} / hora")
    print(f" > Riesgo de falla aceptado en el punto óptimo: {cdf_falla(t_optimo)*100:.2f}%")
    print("-" * 55)

    # 4. Gráfica de Análisis de Decisión
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Eje 1: Curva de Costos
    ax1.set_xlabel('Intervalo de Mantenimiento (Horas)')
    ax1.set_ylabel('Costo Esperado por Hora ($)', color='tab:blue')
    ax1.plot(t_espacio, costos_esperados, color='tab:blue', lw=3, label='Curva de Costo Total')
    ax1.axvline(t_optimo, color='green', linestyle='--', label=f'Intervalo Óptimo: {t_optimo:.1f}h')
    ax1.tick_params(axis='y', labelcolor='tab:blue')

    # Eje 2: Curva de Riesgo
    ax2 = ax1.twinx()
    ax2.set_ylabel('Probabilidad de Falla (Riesgo)', color='tab:red')
    probabilidades = [cdf_falla(t) for t in t_espacio]
    ax2.plot(t_espacio, probabilidades, color='tab:red', alpha=0.3, label='Curva de Riesgo')
    ax2.tick_params(axis='y', labelcolor='tab:red')

    plt.title('Optimización de Mantenimiento: Equilibrio Riesgo vs. Costo')
    fig.tight_layout()
    ax1.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.show()

# --- CASO DE USO ---
# Tiempos de falla registrados (en horas)
historial_fallas = [380, 405, 410, 420, 425, 430, 440, 455, 480]

# Variables Económicas
COSTO_PREVENTIVO = 1500  # Ejemplo: Repuestos + Mano de obra
COSTO_FALLA_TOTAL = 8000 # Ejemplo: Pérdida de producción + Daño colateral

optimizar_mantenimiento_avanzado(historial_fallas, COSTO_PREVENTIVO, COSTO_FALLA_TOTAL)