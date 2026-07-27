# SOAR: Optimización Conjunta en Tiempo Real de la Asignación de Almacenamiento y Programación de Robots en Sistemas Robóticos de Cumplimiento Móvil

Este repositorio contiene la implementación oficial del artículo **"SOAR: Real-Time Joint Optimization of Storage Allocation and Robot Scheduling in Robotic Mobile Fulfillment Systems"**.

## 📖 Introducción

Los Sistemas Robóticos de Cumplimiento Móvil (RMFS, por sus siglas en inglés) son ampliamente adoptados en el almacenamiento moderno. Optimizar las operaciones en tales sistemas es un desafío debido a la naturaleza dinámica de los pedidos y las complejas interacciones entre los agentes.

**SOAR** propone un marco de optimización conjunta en tiempo real que coordina la **Asignación de Pedidos** y la **Programación de Robots** para maximizar el rendimiento y la eficiencia del sistema. Aprovechamos un **Transformador de Grafos Heterogéneos (HGT)** para modelar las complejas interacciones entre robots, estaciones de trabajo y estantes/espacios de almacenamiento, permitiendo que el agente tome decisiones informadas en un entorno dinámico.

## 🏗️ Marco de Trabajo (Framework)

El marco de SOAR utiliza una red neuronal de grafos heterogéneos para codificar el estado del almacén. La arquitectura consta de un codificador basado en HGT y un cabezal de política que genera decisiones para la programación de robots y la asignación de almacenamiento.

![Framework](framework.png)

## 📊 Construcción de Conjunto de Datos Personalizado

Para entrenar o evaluar SOAR en un conjunto de datos personalizado, debe preparar dos archivos: una **Configuración de Diseño** (JSON) y una **Secuencia de Pedidos** (CSV).

### 1. Configuración de Diseño (`.json`)
Este archivo define la estructura física del almacén, incluyendo las ubicaciones de los estantes, las estaciones de trabajo y los robots, así como el inventario inicial.

Ejemplo (`layouts/example.json`):
```json
{
  "x_max": 7,                  // Ancho del mapa del almacén
  "y_max": 7,                  // Alto del mapa del almacén
  "n_sku_types": 4,           // Número total de tipos de SKU únicos
  "shelves": [
    { 
      "coord": [1, 1],         // Coordenada [x, y] del estante
      "inventory": [[0, 5], [1, 8]]  // Lista de pares [sku_id, cantidad]
    },
    ...
  ],
  "workstations": [[0, 0], [6, 0], ...], // Coordenadas de las estaciones de trabajo
  "robots": [[3, 3], [3, 3]]            // Coordenadas iniciales de los robots
}
```

### 2. Secuencia de Pedidos (`.csv`)
Este archivo contiene la secuencia de pedidos a procesar. Cada fila representa un requisito de SKU específico dentro de un pedido más grande.

Ejemplo (`dataset/preprocessed/example_order.csv`):
```csv
pick_order_id,pick_order_detail_id,num,generate_time,sku_id
13120160,23910748,1,2024-04-17 07:13:06,0
13125109,23918430,2,2024-04-17 15:03:10,1
...
```

**Columnas:**
- `pick_order_id`: Identificador único del pedido del cliente (los pedidos con el mismo ID deben procesarse juntos).
- `pick_order_detail_id`: (Opcional) ID único para la línea de artículo específica.
- `num`: Cantidad del SKU requerido.
- `generate_time`: Marca de tiempo cuando el pedido ingresa al sistema (formato: `YYYY-MM-DD HH:MM:SS`).
- `sku_id`: ID del SKU (debe corresponder a `n_sku_types` y al inventario en el JSON de diseño).

## 🚀 Instalación

1. Clone el repositorio:
   ```bash
   git clone https://github.com/yourusername/soar.git
   cd soar
   ```

2. Instale las dependencias requeridas:
   ```bash
   pip install -r requirements.txt
   ```

## 🏃 Uso

### Entrenamiento

Para entrenar el agente SOAR utilizando PPO, ejecute el script `train.py`. Puede especificar el diseño, el número de entornos y otros hiperparámetros.

```bash
python train.py --layout example --num-steps 128 --local-num-envs 8
```

Argumentos Clave:
- `--layout`: El diseño del almacén a utilizar (ej. `example`, `syn`).
- `--model`: Arquitectura del modelo (por defecto: `hgt`).
- `--total-timesteps`: Número total de pasos de entrenamiento.
- `--cuda`: Habilitar la aceleración CUDA.

### Evaluación

Para evaluar un modelo entrenado, utilice la bandera `--only-eval`:

```bash
python train.py --only-eval --checkpoint-path output/checkpoints/your_model.pt
```

## 📂 Estructura del Proyecto

```
soar/
├── algorithms/         # Implementación de HGT y algoritmos de RL
├── dataset/            # Conjunto de datos y scripts de preprocesamiento
├── layouts/            # Configuraciones de diseño del almacén (JSON)
├── doars_env.py        # Implementación del entorno RMFS (Gymnasium)
├── train.py            # Script principal de entrenamiento y evaluación
├── common_args.py      # Argumentos y definiciones comunes
├── requirements.txt    # Dependencias de Python
└── utils.py            # Funciones de utilidad
```
