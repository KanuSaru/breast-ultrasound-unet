# breast-ultrasound-unet

[![tests](https://github.com/KanuSaru/breast-ultrasound-unet/actions/workflows/tests.yml/badge.svg)](https://github.com/KanuSaru/breast-ultrasound-unet/actions/workflows/tests.yml)

[English](README.md) · Español

Una U-Net que delinea tumores de mama en imágenes de ultrasonido, entrenada con el conjunto público BUSI. Es el modelo detrás de:

- E. F. Donado-Fonseca, capítulo de libro (2024): [doi:10.17081/r.book.2025.01.16118](https://doi.org/10.17081/r.book.2025.01.16118)
- E. F. Donado-Fonseca, artículo de revista (2026): [doi:10.22490/25394088.10453](https://doi.org/10.22490/25394088.10453)

Este repositorio conserva el notebook publicado tal como estaba y agrega una nueva ejecución del mismo modelo con una evaluación más estricta, para leer ambos resultados lado a lado.

## Dos versiones

| | Notebook publicado ([`notebooks/original.ipynb`](notebooks/original.ipynb)) | Nueva ejecución ([`notebooks/clean_protocol.ipynb`](notebooks/clean_protocol.ipynb)) |
| --- | --- | --- |
| Modelo | U-Net, 16 filtros base, average pooling, dropout 0.1, entrada de 256×256 | igual |
| Entrenamiento | Adam, entropía cruzada binaria, hasta 75 épocas, parada temprana tras 15 sin mejora | igual |
| División | 80 / 20, en el orden en que `set()` de Python devuelve los archivos, que cambia entre ejecuciones | 70 / 15 / 15 entrenamiento / validación / prueba, por clase, con semilla fija |
| La parada temprana mira | el conjunto de prueba | el de validación; el de prueba se usa una sola vez, al final |
| Imágenes con dos máscaras de tumor | solo la primera máscara | la unión de todas |
| Se reporta | exactitud por píxel | Dice e IoU por imagen, con la exactitud por píxel para comparar |

Por qué importan esos cambios:

- **Parar con el conjunto de prueba** elige la época a la que justo le va mejor en esas mismas imágenes, así que el resultado de prueba sale optimista.
- **La exactitud por píxel** la domina el fondo: la mayor parte de cada imagen no es tumor, así que un modelo que dibuja mal el contorno puede pasar del 90 %. Dice e IoU miden cuánto se solapan el área de tumor predicha y la real.
- **Una división que cambia entre ejecuciones** impide reproducir un resultado exactamente.

## Resultados

Nueva ejecución en una GPU T4 de Kaggle (Keras 3.13, semilla 42). La parada temprana eligió la época 38 de 53. Conjunto de prueba: 96 imágenes (65 benignas, 31 malignas), nunca vistas durante el entrenamiento ni la selección del modelo.

| | Notebook publicado | Nueva ejecución (prueba) |
| --- | --- | --- |
| Exactitud por píxel | 94.9 % (en las imágenes usadas para la parada temprana) | 93.5 % |
| Dice, media ± DE (mediana) | no medido | 0.59 ± 0.35 (0.72) |
| IoU, media ± DE (mediana) | no medido | 0.50 ± 0.33 (0.56) |

Por clase, en el conjunto de prueba:

| | n | Dice, media (mediana) | IoU, media (mediana) | Exactitud por píxel |
| --- | --- | --- | --- | --- |
| Benigno | 65 | 0.61 (0.78) | 0.53 (0.64) | 95.8 % |
| Maligno | 31 | 0.54 (0.70) | 0.44 (0.54) | 88.6 % |

Qué dicen los números:

- **La exactitud por píxel casi no cambia; Dice cuenta otra historia.** Con el protocolo más estricto la exactitud por píxel es 93.5 %, cerca del 94.9 % publicado. Pero el Dice medio es 0.59, porque el modelo a veces no encuentra el tumor, o casi no lo encuentra: 11 de las 96 imágenes de prueba sacan 0 y 20 quedan por debajo de 0.1, mientras que 39 llegan a 0.8 o más. Una predicción en blanco igual acierta la mayoría de los píxeles, y por eso la exactitud por píxel esconde esos fallos.
- **Los casos malignos puntúan más bajo** (Dice medio de 0.54 frente a 0.61 en los benignos), aunque la diferencia es pequeña al lado de la dispersión dentro de cada clase.
- **Las dos exactitudes por píxel no son del todo comparables.** Vienen de divisiones distintas, y la publicada se midió en las imágenes que también eligieron la época de parada.

![Peor, mediano y mejor caso de prueba según Dice](results/test_examples.png)

La peor, la mediana y la mejor imagen de prueba según Dice, elegidas automáticamente. Las curvas de entrenamiento están en [`results/training_curves.png`](results/training_curves.png), y cada puntaje por imagen, con la división exacta, en [`results/results.json`](results/results.json).

## Datos

[BUSI](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset): 780 imágenes de ultrasonido de mama del Hospital Baheya (El Cairo) con máscaras de tumor dibujadas por radiólogos. Como el original, usa las imágenes benignas (437) y malignas (210); las normales no tienen tumor que delinear. Las imágenes no están incluidas aquí; descárgalas de Kaggle.

> Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. *Data in Brief* 28 (2020) 104863. [doi:10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863)

## Cómo correrlo

En Kaggle, con una GPU gratuita, usando el [CLI de Kaggle](https://github.com/Kaggle/kaggle-cli):

```bash
kaggle kernels push --accelerator NvidiaTeslaT4   # sube el notebook con kernel-metadata.json y lo ejecuta
kaggle kernels status erickdonado/busi-u-net-clean-protocol
kaggle kernels output erickdonado/busi-u-net-clean-protocol -p outputs/
```

Para correrlo con tu propia cuenta, cambia `id` en `kernel-metadata.json` a `tu-usuario/busi-u-net-clean-protocol` y úsalo en los dos últimos comandos.

O localmente, con el conjunto descomprimido y cualquier backend de Keras 3: pon la ruta en `DATA`, en la celda *Settings* del notebook, y ejecuta todas las celdas.

```bash
pip install -r requirements.txt
jupyter lab notebooks/clean_protocol.ipynb
```

El notebook recorre el protocolo paso a paso, como el original. Escribe `results.json` (cada métrica, por imagen y por clase, y qué imágenes fueron a cada parte de la división), `history.json`, `training_curves.png`, `test_examples.png` (el mejor, el mediano y el peor caso de prueba según Dice, para que los ejemplos no sean escogidos a mano) y el modelo entrenado. En CPU es muy lento: en la CPU de un Steam Deck la primera época tardó unos 11 minutos, frente a unos 5 segundos por época en la T4.

## Pruebas

```bash
pip install -r requirements-dev.txt
pytest
```

Ejecutan el código del propio notebook (sus celdas marcadas `library`) y revisan, con un conjunto falso pequeño, las partes que no necesitan GPU: que se encuentre cada imagen con todas sus máscaras, que la división esté estratificada, completa, sin solapamiento y que no dependa del orden de los archivos, que las máscaras se unan, y que Dice e IoU den los valores correctos.

## Licencia

MIT para el código. BUSI tiene sus propios términos; revisa la página del conjunto.
