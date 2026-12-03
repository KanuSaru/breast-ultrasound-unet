# breast-ultrasound-unet

[![tests](https://github.com/KanuSaru/breast-ultrasound-unet/actions/workflows/tests.yml/badge.svg)](https://github.com/KanuSaru/breast-ultrasound-unet/actions/workflows/tests.yml)

[English](README.md) · Español

Una U-Net que delinea tumores de mama en imágenes de ultrasonido, entrenada con el conjunto público BUSI. Es el modelo detrás de:

- E. F. Donado-Fonseca, capítulo de libro (2024): [doi:10.17081/r.book.2025.01.16118](https://doi.org/10.17081/r.book.2025.01.16118)
- E. F. Donado-Fonseca, artículo de revista (2026): [doi:10.22490/25394088.10453](https://doi.org/10.22490/25394088.10453)

Este repositorio conserva el notebook publicado tal como estaba, agrega una nueva ejecución del mismo modelo con una evaluación más estricta, para leer ambos resultados lado a lado, y luego intenta mejorarlo con ese mismo protocolo.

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

## Cómo mejorarlo

La debilidad principal de la nueva ejecución son los tumores que no encuentra, no los contornos imprecisos. Dos notebooks más atacan eso con **la misma división y el mismo conjunto de prueba**, así que todos los números son comparables:

| | [`notebooks/improved.ipynb`](notebooks/improved.ipynb) | [`notebooks/nnunet_baseline.ipynb`](notebooks/nnunet_baseline.ipynb) |
| --- | --- | --- |
| Modelo | decodificador U-Net sobre un codificador EfficientNet-B0 preentrenado en ImageNet | la U-Net 2D que [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) configura sola (PyTorch) |
| Pérdida | entropía cruzada + Dice | la de nnU-Net (entropía cruzada + Dice) |
| Aumento de datos | volteos horizontales, rotación, escala, desplazamientos, deformaciones elásticas suaves, brillo/contraste, ruido speckle | el de nnU-Net |
| Entrada | rellenada a un cuadrado (sin estirar), 256×256 | la que elige nnU-Net, a resolución nativa |
| Optimizador | AdamW, calentamiento y luego decaimiento coseno | el de nnU-Net (SGD, decaimiento polinomial), 250 épocas en vez de 1.000 para caber en una sesión de Kaggle |
| La parada temprana mira | el Dice de validación | el checkpoint final de nnU-Net |
| Umbral y posprocesamiento | elegidos en validación: umbral, quedarse con la región más grande, rellenar huecos; predicciones promediadas con la imagen reflejada | el reflejo por defecto de nnU-Net (en ambos ejes, incluido el vertical, también al entrenar; el notebook mejorado nunca voltea verticalmente) |

Ambos se evalúan a la resolución original de cada imagen, contra la unión de sus máscaras; la nueva ejecución de arriba se evaluó a 256×256. Dice cambia poco con la resolución, pero conviene saberlo al comparar.

nnU-Net sirve de vara de medir: es la referencia estándar en segmentación de imágenes médicas y es difícil de superar. Si la U-Net mejorada se le acerca, lo que falta es sobre todo cuestión de datos. Los modelos basados en SAM, como MedSAM, quedaron fuera porque necesitan una caja o un punto como pista en cada imagen, y los híbridos con transformers (TransUNet, Swin-UNet) rara vez superan a una CNN bien ajustada en un conjunto tan pequeño.

**Resultados: aún sin correr.** Los dos notebooks se ejecutaron de principio a fin con un conjunto falso pequeño, y su código de datos, aumento, posprocesamiento y evaluación tiene pruebas, pero los números con BUSI se agregarán aquí después de correrlos en Kaggle.

## Datos

[BUSI](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset): 780 imágenes de ultrasonido de mama del Hospital Baheya (El Cairo) con máscaras de tumor dibujadas por radiólogos. Como el original, usa las imágenes benignas (437) y malignas (210); las normales no tienen tumor que delinear. Las imágenes no están incluidas aquí; descárgalas de Kaggle.

> Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. *Data in Brief* 28 (2020) 104863. [doi:10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863)

## Cómo correrlo

En Kaggle, con una GPU gratuita, usando el [CLI de Kaggle](https://github.com/Kaggle/kaggle-cli):

```bash
kaggle kernels push -p kaggle/clean_protocol --accelerator NvidiaTeslaT4   # sube el notebook y lo ejecuta
kaggle kernels status erickdonado/busi-u-net-clean-protocol
kaggle kernels output erickdonado/busi-u-net-clean-protocol -p outputs/
```

Cada notebook tiene su carpeta en `kaggle/` con su `kernel-metadata.json`: `clean_protocol` (`busi-u-net-clean-protocol`), `improved` (`busi-u-net-improved`) y `nnunet_baseline` (`busi-nnu-net-baseline`). Los dos últimos necesitan internet, que su metadata pide, para descargar los pesos de ImageNet e instalar nnU-Net. Para correrlos con tu propia cuenta, cambia `id` en la metadata a `tu-usuario/...` y úsalo en los dos últimos comandos.

O localmente, con el conjunto descomprimido y cualquier backend de Keras 3 (PyTorch para nnU-Net): pon la ruta en `DATA`, en la celda *Settings* del notebook, y ejecuta todas las celdas.

```bash
pip install -r requirements.txt
jupyter lab notebooks/clean_protocol.ipynb
```

Cada notebook recorre su método paso a paso, como el original. El del protocolo limpio escribe `results.json` (cada métrica, por imagen y por clase, y qué imágenes fueron a cada parte de la división), `history.json`, `training_curves.png`, `test_examples.png` (el mejor, el mediano y el peor caso de prueba según Dice, para que los ejemplos no sean escogidos a mano) y el modelo entrenado; el mejorado escribe los mismos archivos con el prefijo `improved_`, y el de nnU-Net escribe `nnunet_results.json` y `nnunet_test_examples.png` (sus checkpoints quedan en su carpeta temporal de trabajo). En CPU es muy lento: en la CPU de un Steam Deck la primera época tardó unos 11 minutos, frente a unos 5 segundos por época en la T4.

## Pruebas

```bash
pip install -r requirements-dev.txt
pytest
```

Ejecutan el código de los propios notebooks (sus celdas marcadas `library`) y revisan, con un conjunto falso pequeño, las partes que no necesitan GPU: que se encuentre cada imagen con todas sus máscaras, que la división esté estratificada, completa, sin solapamiento, que no dependa del orden de los archivos y que sea la misma en los tres notebooks, que las máscaras se unan, que Dice e IoU den los valores correctos, que el relleno se deshaga hasta el tamaño original, que el volteo de la predicción se deshaga en el eje correcto, que el aumento de datos mantenga cada imagen alineada con su máscara, que el posprocesamiento y la elección del umbral funcionen, y que la exportación a nnU-Net tenga los archivos y etiquetas correctos.

## Licencia

MIT para el código. BUSI tiene sus propios términos; revisa la página del conjunto.
