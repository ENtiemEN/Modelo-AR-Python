import dash
from dash import dcc, html, dash_table
from dash.dependencies import Input, Output, State
import plotly.graph_objs as go
from statsmodels.tsa.stattools import acf, pacf
import pandas as pd
import os

# Importar módulos locales
from src.data_loader import load_data
from src.models import get_aic_bic_table, fit_ar_model, check_residuals, ar_train_test_predict, train_ml_models

# --- Configuración Inicial ---
csv_path = os.path.join('data', 'regresion2.csv')
df = load_data(csv_path)
available_afps = [c for c in df.columns if c != 'Fecha' and c != 'fecha_dt']

app = dash.Dash(__name__,
                title="AFP Analytics AR/ML",
                suppress_callback_exceptions=True)
server = app.server

# Configuración oscura para gráficas Plotly
TEMPLATE_THEME = "plotly_dark"
COLOR_NEON = "#66fcf1"
COLOR_BG = "#1f2833"

# --- LAYOUT ---
app.layout = html.Div([
    
    # Encabezado
    html.Div([
        html.H1("Dashboard de Rentabilidad AFP", style={'textAlign': 'center', 'marginBottom': '0px'}),
        html.P("Análisis de Series Temporales, Modelos AR y Machine Learning", style={'textAlign': 'center', 'color': '#aaa'})
    ], style={'padding': '20px'}),

    # Tabs Principales
    dcc.Tabs(id="tabs-main", value='tab-explorer', className='custom-tabs', children=[
        dcc.Tab(label='1. Explorador de Series', value='tab-explorer', className='custom-tab', selected_className='custom-tab--selected'),
        dcc.Tab(label='2. Análisis Estadístico (ACF/PACF)', value='tab-stats', className='custom-tab', selected_className='custom-tab--selected'),
        dcc.Tab(label='3. Validación de Residuos', value='tab-validation', className='custom-tab', selected_className='custom-tab--selected'),
        dcc.Tab(label='4. Predicción AR (80/20)', value='tab-prediction', className='custom-tab', selected_className='custom-tab--selected'),
        dcc.Tab(label='5. Machine Learning (XGB/RF)', value='tab-ml', className='custom-tab', selected_className='custom-tab--selected'),
    ]),

    # Contenedor del contenido
    html.Div(id='tabs-content', style={'padding': '20px', 'maxWidth': '1200px', 'margin': 'auto'})

])

# --- CALLBACK PARA RENDERIZAR TABS ---
@app.callback(Output('tabs-content', 'children'), Input('tabs-main', 'value'))
def render_content(tab):
    
    # Selector de AFP (Común para casi todos los tabs)
    afp_selector = html.Div([
        html.Label("Seleccione Serie Temporal (AFP):", style={'color': COLOR_NEON}),
        dcc.Dropdown(
            id='afp-dropdown',
            options=[{'label': i, 'value': i} for i in available_afps],
            value=available_afps[0],
            clearable=False
        )
    ], style={'marginBottom': '20px'})

    if tab == 'tab-explorer':
        return html.Div([
            html.Div([
                html.H3("Explorador Histórico"),
                html.Label("Seleccione una o varias series para comparar:"),
                dcc.Dropdown(
                    id='multi-afp-dropdown',
                    options=[{'label': i, 'value': i} for i in available_afps],
                    value=[available_afps[0]], # Selección múltiple por defecto
                    multi=True
                ),
            ], className='card'),
            
            html.Div([
                dcc.Loading(
                    id="loading-explorer",
                    type="circle",
                    color="#66fcf1",
                    children=[dcc.Graph(id='explorer-graph', style={'height': '600px'})]
                )
            ], className='card')
        ])

    elif tab == 'tab-stats':
        return html.Div([
            html.Div([afp_selector], className='card'),
            
            html.Div([
                html.H3("Análisis de Autocorrelación"),
                html.Label("Número de Lags:"),
                dcc.Slider(id='lag-slider', min=10, max=40, step=1, value=20, marks={i: str(i) for i in range(10, 41, 5)}),
                html.Br(),
                dcc.Loading(
                    id="loading-stats",
                    type="circle",
                    color="#66fcf1",
                    children=[
                        html.Div([
                            dcc.Graph(id='acf-graph', style={'display': 'inline-block', 'width': '49%'}),
                            dcc.Graph(id='pacf-graph', style={'display': 'inline-block', 'width': '49%'})
                        ])
                    ]
                )
            ], className='card'),

            html.Div([
                html.H3("Selección de Modelo AR (AIC/BIC)"),
                dcc.Loading(
                    id="loading-aic-table",
                    type="circle",
                    color="#66fcf1",
                    children=[
                        html.Div([
                            html.Div(id='aic-table-container'),
                            html.Div(id='recommended-model-msg', style={'marginTop': '10px', 'color': COLOR_NEON, 'fontWeight': 'bold'})
                        ])
                    ]
                )
            ], className='card')
        ])

    elif tab == 'tab-validation':
        return html.Div([
            html.Div([
                afp_selector,
                html.Label("Orden AR (p) manual:", style={'marginTop': '10px'}),
                dcc.Dropdown(id='p-selector', options=[{'label': f"AR({i})", 'value': i} for i in range(1, 7)], value=1, clearable=False)
            ], className='card'),

            html.Div([
                html.H3("Análisis de Residuos"),
                dcc.Loading(
                    id="loading-validation",
                    type="circle",
                    color="#66fcf1",
                    children=[
                        html.Div([
                            dcc.Graph(id='residuals-time-graph'),
                            html.Hr(style={'borderColor': '#444'}),
                            html.Div([
                                html.Div([dcc.Graph(id='residuals-acf-graph')], style={'width': '60%', 'display': 'inline-block'}),
                                html.Div(id='ljung-box-results', style={'width': '35%', 'display': 'inline-block', 'verticalAlign': 'top', 'padding': '20px'})
                            ])
                        ])
                    ]
                )
            ], className='card')
        ])

    elif tab == 'tab-prediction':
        return html.Div([
            html.Div([
                afp_selector,
                html.Label("Orden AR para predicción:"),
                dcc.Dropdown(id='p-selector-pred', options=[{'label': f"AR({i})", 'value': i} for i in range(1, 7)], value=1, clearable=False)
            ], className='card'),

            html.Div([
                html.H3("Validación Train/Test (80/20)"),
                dcc.Loading(
                    id="loading-prediction",
                    type="circle",
                    color="#66fcf1",
                    children=[
                        html.Div([
                            dcc.Graph(id='prediction-graph'),
                            html.Div(id='prediction-metrics', style={'display': 'flex', 'justifyContent': 'space-around', 'marginTop': '20px'})
                        ])
                    ]
                )
            ], className='card')
        ])
    
    elif tab == 'tab-ml':
        return html.Div([
            html.Div([afp_selector], className='card'),
            html.Div([
                html.H3("Machine Learning vs Realidad"),
                html.P("Comparativa usando Random Forest y XGBoost (basado en 6 lags previos)."),
                dcc.Loading(
                    id="loading-ml",
                    type="circle",
                    color="#66fcf1",
                    children=[dcc.Graph(id='ml-graph')]
                )
            ], className='card')
        ])

# --- CALLBACKS LÓGICOS ---

# 1. Explorer Graph
@app.callback(Output('explorer-graph', 'figure'), Input('multi-afp-dropdown', 'value'))
def update_explorer(selected_afps):
    fig = go.Figure()
    if not selected_afps:
        selected_afps = [available_afps[0]]
        
    # Agregar traces con showlegend=True explícito
    for afp in selected_afps:
        fig.add_trace(go.Scatter(
            x=df['fecha_dt'],      # Usar datetime en lugar de strings
            y=df[afp],
            mode='lines',
            name=afp,
            showlegend=True        # Forzar visibilidad de leyenda incluso con 1 serie
        ))

    # Generar ticks en español para el eje X
    mes_es = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
    date_range = pd.date_range(df['fecha_dt'].min(), df['fecha_dt'].max(), freq='3MS')  # Cada 3 meses
    ticktext_es = [f"{mes_es[d.month-1]}{d.year}" for d in date_range]

    # Habilitar RangeSlider para el zoom dinámico
    fig.update_layout(
        template=TEMPLATE_THEME,
        title="Histórico de Rentabilidad",
        xaxis=dict(
            rangeslider=dict(
                visible=True,
                thickness=0.08     # Aumentar de 0.05 a 0.08 para mejor visibilidad
            ),
            type="date",           # date en lugar de category (elimina flickering)
            tickmode='array',      # Modo de ticks personalizado
            tickvals=date_range,   # Posiciones de los ticks
            ticktext=ticktext_es   # Textos en español (Ene2016, Feb2016, etc.)
        ),
        yaxis_title="Rentabilidad (%)",
        legend=dict(
            orientation="h",       # Horizontal
            yanchor="bottom",      # Anclar desde abajo
            y=-1.00,              # Mover leyenda MUY ABAJO del rangeslider (SIN superposición)
            xanchor="center",
            x=0.5,
            bgcolor="rgba(31, 40, 51, 0.9)",  # Fondo semi-transparente
            bordercolor="#45a29e",             # Borde con color del tema
            borderwidth=1                       # Ancho del borde
        ),
        margin=dict(
            b=200,                 # Margen amplio para rangeslider + espacio + leyenda
            l=60,                  # Margen izquierdo para etiquetas Y
            r=30,                  # Margen derecho
            t=60                   # Margen superior para título
        ),
        hovermode='x unified'      # Hover mejorado para múltiples series
    )
    return fig

# 2. Stats (ACF/PACF/Table)
@app.callback(
    [Output('acf-graph', 'figure'), Output('pacf-graph', 'figure'), 
     Output('aic-table-container', 'children'), Output('recommended-model-msg', 'children')],
    [Input('afp-dropdown', 'value'), Input('lag-slider', 'value')]
)
def update_stats(afp_name, lags):
    series = df.set_index('fecha_dt')[afp_name].dropna()
    
    # ACF Plot
    acf_vals = acf(series, nlags=lags)
    fig_acf = go.Figure(data=[go.Bar(x=list(range(len(acf_vals))), y=acf_vals, marker_color=COLOR_NEON)])
    fig_acf.update_layout(title="Autocorrelación (ACF)", template=TEMPLATE_THEME)
    
    # PACF Plot
    pacf_vals = pacf(series, nlags=lags)
    fig_pacf = go.Figure(data=[go.Bar(x=list(range(len(pacf_vals))), y=pacf_vals, marker_color='#ff00ff')]) # Neon Pink
    fig_pacf.update_layout(title="Autocorrelación Parcial (PACF)", template=TEMPLATE_THEME)
    
    # AIC/BIC Table
    df_res, best_p = get_aic_bic_table(series)
    
    table = dash_table.DataTable(
        data=df_res.to_dict('records'),
        columns=[{"name": i, "id": i} for i in df_res.columns],
        style_header={'backgroundColor': 'rgb(30, 30, 30)', 'color': 'white'},
        style_cell={'backgroundColor': 'rgb(50, 50, 50)', 'color': 'white'},
    )
    
    msg = f"El modelo recomendado basado en AIC es: AR({best_p})"
    
    return fig_acf, fig_pacf, table, msg

# 3. Validation (Residuals)
@app.callback(
    [Output('residuals-time-graph', 'figure'), Output('residuals-acf-graph', 'figure'), Output('ljung-box-results', 'children')],
    [Input('afp-dropdown', 'value'), Input('p-selector', 'value')]
)
def update_validation(afp_name, p):
    series = df.set_index('fecha_dt')[afp_name].dropna()
    model_fit = fit_ar_model(series, p)
    resid = model_fit.resid
    
    # Time plot
    fig_time = go.Figure(go.Scatter(y=resid, mode='lines', name='Residuos', line=dict(color='#ff6b6b')))
    fig_time.update_layout(title="Residuos en el tiempo", template=TEMPLATE_THEME)
    
    # ACF resid
    acf_res, lb_pvalue = check_residuals(resid)
    fig_acf = go.Figure(go.Bar(y=acf_res, marker_color='#ff6b6b'))
    fig_acf.update_layout(title="ACF de Residuos", template=TEMPLATE_THEME)
    
    # Ljung Box Text
    lb_text = html.Div([
        html.H4("Test Ljung-Box"),
        html.P(f"P-Value: {lb_pvalue:.4f}"),
        html.P("Interpretación: " + ("Es Ruido Blanco (Modelo Bueno)" if lb_pvalue > 0.05 else "Hay correlación serial (Modelo Mejorable)"), 
               style={'color': '#00ff00' if lb_pvalue > 0.05 else '#ff0000', 'fontWeight': 'bold'})
    ])
    
    return fig_time, fig_acf, lb_text

# 4. Prediction
@app.callback(
    [Output('prediction-graph', 'figure'), Output('prediction-metrics', 'children')],
    [Input('afp-dropdown', 'value'), Input('p-selector-pred', 'value')]
)
def update_prediction(afp_name, p):
    series = df.set_index('fecha_dt')[afp_name].dropna()
    train, test, preds, rmse, mae = ar_train_test_predict(series, p)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=train.index, y=train, name='Entrenamiento', line=dict(color='gray')))
    fig.add_trace(go.Scatter(x=test.index, y=test, name='Real (Test)', line=dict(color=COLOR_NEON)))
    fig.add_trace(go.Scatter(x=preds.index, y=preds, name=f'Predicción AR({p})', line=dict(color='#ff00ff', dash='dash')))
    
    fig.update_layout(title="Predicción Out-of-Sample", template=TEMPLATE_THEME)
    
    metrics = [
        html.Div([html.Div("RMSE", className="metric-label"), html.Div(f"{rmse:.4f}", className="metric-value")]),
        html.Div([html.Div("MAE", className="metric-label"), html.Div(f"{mae:.4f}", className="metric-value")])
    ]
    
    return fig, metrics

# 5. ML Models
@app.callback(Output('ml-graph', 'figure'), Input('afp-dropdown', 'value'))
def update_ml(afp_name):
    series = df.set_index('fecha_dt')[afp_name].dropna()
    y_test, pred_rf, pred_xgb = train_ml_models(series)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_test.index, y=y_test, name='Real', line=dict(color='white', width=2)))
    fig.add_trace(go.Scatter(x=y_test.index, y=pred_rf, name='Random Forest', line=dict(color='#00ff00', width=1)))
    fig.add_trace(go.Scatter(x=y_test.index, y=pred_xgb, name='XGBoost', line=dict(color='#ff00ff', width=1)))
    
    fig.update_layout(title="Comparativa Modelos ML (Test Set)", template=TEMPLATE_THEME)
    return fig

if __name__ == '__main__':
    app.run(debug=True)