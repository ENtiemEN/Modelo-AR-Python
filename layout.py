from dash import dcc, html
import plotly.graph_objs as go

def create_layout(df_columns):
    return html.Div([
        html.H1("Dashboard de Rentabilidad AFP (Modelo AR)", style={'textAlign': 'center'}),
        
        html.Div([
            html.Label("Seleccione la AFP/Indicador para analizar:"),
            dcc.Dropdown(
                id='column-selector',
                options=[{'label': col, 'value': col} for col in df_columns if col != 'fecha_dt' and col != 'Fecha'],
                value=df_columns[1], # Valor por defecto
                clearable=False
            ),
        ], style={'width': '50%', 'margin': 'auto', 'padding': '20px'}),

        html.Div([
            html.Label("Seleccione número de Lags (Retardos):"),
            dcc.Slider(
                id='lag-slider',
                min=1,
                max=12,
                step=1,
                value=1,
                marks={i: str(i) for i in range(1, 13)}
            )
        ], style={'width': '50%', 'margin': 'auto', 'padding': '20px'}),

        # Gráfico Principal
        dcc.Graph(id='ar-prediction-graph'),
        
        # Métrica de Error
        html.Div(id='model-metrics', style={'textAlign': 'center', 'fontWeight': 'bold', 'marginTop': '20px'})
    ])