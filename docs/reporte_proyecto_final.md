# Proyecto final — Deep Learning

**Título:** Clasificación de residuos para reciclaje mediante aprendizaje por transferencia (MobileNetV2)

**Autor:** Walter Miguel Lahor Salguero

**Asignatura:** Deep Learning — Maestría en Ingeniería de Software Avanzado

**Enfoque:** adaptación de un modelo preentrenado (transfer learning / fine-tuning), no entrenamiento de una CNN desde cero.

**Código:**

- Google Colab (público): [https://colab.research.google.com/drive/1RFJ6Dtlkwgvoo724neZSFyCW5CP5zfsZ?usp=sharing](https://colab.research.google.com/drive/1RFJ6Dtlkwgvoo724neZSFyCW5CP5zfsZ?usp=sharing)
- GitHub (público): [https://github.com/micki-lahor-ucb/proyecto-final-dl](https://github.com/micki-lahor-ucb/proyecto-final-dl)

**Dataset (enlace público):** [https://www.kaggle.com/datasets/mostafaabla/garbage-classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)

---

## Paso 1. Dominio de aplicación

Este trabajo clasifica una foto de un residuo del hogar en una de 12 categorías: batería, orgánico, vidrio marrón, verde o blanco, cartón, papel, plástico, metal, ropa, calzado y rechazo. Sirve como prototipo para ayudar a separar basura; no pretende operar una planta ni dictaminar si un objeto es reciclable de verdad.

Elegí este tema por tres motivos prácticos. Primero, es un problema real y fácil de explicar. Segundo, son imágenes con un dataset mediano, que es justo el caso en el que en clase se recomendó transfer learning en lugar de armar una CNN desde cero. Tercero, se clasifican objetos, no personas, así que no aparece el sesgo por nacionalidad, género o edad que había que evitar.

---

## Paso 2. Recopilación de datos

| Ítem | Detalle |
| --- | --- |
| Nombre | Garbage Classification (Mostafa Abla) |
| Origen | Kaggle (autorizado por la consigna) |
| Enlace | https://www.kaggle.com/datasets/mostafaabla/garbage-classification |
| Tipo | Imágenes RGB etiquetadas por carpeta |
| Clases | 12 (listadas abajo) |
| Volumen | 15.515 imágenes |
| Persistencia | API de Kaggle → Google Drive; en la sesión de Colab se copió a disco local para entrenar |

**Representatividad.** Hay de todo lo que uno esperaría en basura doméstica: orgánico, envases, vidrio, ropa, baterías y rechazo. Las fotos, eso sí, son bastante “de estudio”: el objeto aparece centrado y el fondo está limpio. En una cinta real habría suciedad, bolsas y varios objetos a la vez; ese desfase hay que tenerlo en cuenta al leer las métricas.

**Balance.** `clothes` se lleva 5.325 imágenes (el 34,3 % del total). La más chica es `brown-glass`, con 607. La relación es de casi 9 a 1, así que si uno mira solo accuracy el modelo puede “ganar” acertando ropa. Por eso entrené con **class weights** y reporto **F1 macro** además de la **matriz de confusión**.

| Clase | Imágenes | Clase | Imágenes |
| --- | ---: | --- | ---: |
| battery | 945 | metal | 769 |
| biological | 985 | paper | 1.050 |
| brown-glass | 607 | plastic | 865 |
| cardboard | 891 | shoes | 1.977 |
| clothes | 5.325 | trash | 697 |
| green-glass | 629 | white-glass | 775 |

![Distribución de imágenes por clase](figuras/eda_balance_clases.png)

*Figura 1. Balance del dataset: `clothes` domina; `brown-glass` es la clase más chica.*

![Muestras por clase (224×224)](figuras/eda_muestras.png)

*Figura 2. Ejemplos de cada clase redimensionados a 224×224 (entrada de MobileNetV2).*

**Ética / sesgo demográfico.** El dataset no etiqueta personas. El riesgo que sí importa es operativo: si una batería sale como `trash`, el costo ambiental es alto. Tampoco corresponde vender el modelo como un clasificador “certificado” de reciclaje.

**Partición.** 70 / 15 / 15 estratificado, semilla 42.

| Split | Imágenes |
| --- | ---: |
| Train | 10.860 |
| Validación | 2.327 |
| Test | 2.328 |

Antes de entrenar verifiqué que hubiera **12 carpetas de clase**. Si el zip se lee mal y queda una sola carpeta, las métricas salen perfectas y no significan nada.

---

## Paso 3. Arquitectura y justificación

### Por qué no una CNN desde cero

En clase se advirtió que una CNN desde cero, con pocas fotos por clase o unos 10.000 ejemplos, suele estancarse cerca del 68 % y come semanas de GPU. Acá hay 15.515 imágenes, pero 9 de las 12 clases no llegan a 1.000. Con ese tamaño tiene más sentido **transfer learning**.

### Backbone, pérdida y salida

- **MobileNetV2** preentrenado en ImageNet. Lo nombraron en clase, entra bien en la T4 de Colab y ya trae filtros útiles (bordes, texturas, formas).
- Entrada 224×224×3, con el preproceso de ImageNet.
- Salida **Softmax** a 12 clases.
- Pérdida: **sparse categorical crossentropy**.
- Batch size **32** (en la T4 no hubo problemas de memoria).
- En la sonda comparé Adam 0,001, Adam 0,0001 y RMSprop 0,001.

### Arquitectura inicial (baseline)

1. MobileNetV2 congelado (`include_top=False`).
2. `GlobalAveragePooling2D`.
3. `Dropout(0,30)`.
4. `Dense(12, Softmax)`.

Solo se entrena la cabeza. Quería un baseline que corriera rápido y se pudiera defender.

### Arquitectura final y por qué cambió

La sonda de 3 épocas (Paso 5) se quedó con **la misma cabeza simple, Adam 0,001 y sin aumentación**. Las pruebas con `Dense(128, ReLU)` y aumentación bajaron la validación (0,896 y 0,916 contra 0,945). No las usé: no tenía sentido meter capas de más si en val iban peor.

Lo que sí cambié fue el **fine-tuning**. Descongelé los últimos ~20 bloques de MobileNetV2, bajé el learning rate a `1e-5` y dejé BatchNormalization congelada. La val accuracy pasó de 0,950 a 0,959 y el F1 macro de test de 0,9166 a 0,9203. En resumen, la red final no es más ancha: es el mismo clasificador, con parte del backbone ya no congelado.

![Arquitectura inicial (baseline)](figuras/arquitectura_inicial.png)

*Figura 3. Arquitectura inicial: MobileNetV2 congelado + Dropout + Softmax(12).*

![Arquitectura final (mejor sonda + fine-tuning)](figuras/arquitectura_final.png)

*Figura 4. Arquitectura final: misma cabeza; cambian los últimos bloques de MobileNetV2, ahora entrenables.*

---

## Paso 4. Implementación

| Recurso | URL |
| --- | --- |
| Notebook Colab (público) | https://colab.research.google.com/drive/1RFJ6Dtlkwgvoo724neZSFyCW5CP5zfsZ?usp=sharing |
| Repositorio GitHub | https://github.com/micki-lahor-ucb/proyecto-final-dl |
| Dataset | https://www.kaggle.com/datasets/mostafaabla/garbage-classification |

Notebook en Python con TensorFlow/Keras (`MobileNetV2` de `tf.keras.applications`). El F1 y la matriz de confusión salen de scikit-learn. Los checkpoints `.keras` y las figuras quedaron en `MyDrive/proyecto_final_dl/garbage/outputs/`.

---

## Paso 5. Entrenamiento y ajuste

Para no llenar el informe de logs, dejo solo épocas de inicio, mitad y final. Usé EarlyStopping sobre `val_loss` (paciencia 3) y ReduceLROnPlateau, y me quedé con los pesos de mejor validación.

**Hardware.** GPU de Colab. El baseline (cabeza entrenable, backbone congelado, 12 épocas) tardó **6,34 minutos**. Lo que más tiempo se llevó fue hacer la sonda, volver a entrenar la cabeza y el fine-tuning, todo en la misma sesión.

**Sonda de hiperparámetros (3 épocas; LR y optimizador; batch 32):**

| Nombre | Optimizador | LR | Cabeza | Aumentación | Mejor val accuracy | Último val loss |
| --- | --- | ---: | --- | --- | ---: | ---: |
| adam_1e-3_simple | Adam | 0,001 | Dropout + Softmax | No | **0,9446** | 0,1848 |
| adam_1e-4_extended_aug | Adam | 0,0001 | Dense(128, ReLU) + Dropout + Softmax | Sí | 0,8960 | 0,3872 |
| rmsprop_1e-3_extended_aug | RMSprop | 0,001 | Dense(128, ReLU) + Dropout + Softmax | Sí | 0,9162 | 0,2787 |

**Ganadora:** `adam_1e-3_simple`. Con esa configuración reentrené la cabeza y después hice fine-tuning.

**Épocas representativas — modelo inicial (backbone congelado):**

| Época | loss | accuracy | val_loss | val_accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,7396 | 0,8265 | 0,2358 | 0,9347 |
| 7 | 0,1421 | 0,9649 | 0,1737 | 0,9493 |
| 12 | 0,1070 | 0,9764 | 0,1595 | 0,9502 |

**Épocas representativas — reentrenamiento de la cabeza ganadora:**

| Época | loss | accuracy | val_loss | val_accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,7362 | 0,8247 | 0,2416 | 0,9308 |
| 6 | 0,1658 | 0,9609 | 0,1690 | 0,9497 |
| 10 | 0,1106 | 0,9725 | 0,1658 | 0,9510 |

**Épocas representativas — fine-tuning (últimos bloques):**

| Época | loss | accuracy | val_loss | val_accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,1161 | 0,9703 | 0,1615 | 0,9519 |
| 3 | 0,0758 | 0,9816 | 0,1568 | 0,9575 |
| 5 | 0,0531 | 0,9874 | 0,1579 | 0,9592 |

El fine-tuning se detuvo en la época 5 por EarlyStopping.

![Curvas de entrenamiento — arquitectura inicial](figuras/curvas_inicial.png)

*Figura 5. Baseline: la validación se estabiliza cerca de 0,95; el train sigue bajando (inicio de sobreajuste suave).*

![Curvas — reentrenamiento de la cabeza ganadora](figuras/curvas_final_cabeza.png)

*Figura 6. Reentrenamiento de la cabeza simple (Adam 0,001). El comportamiento es muy parecido al baseline.*

![Curvas — fine-tuning de últimos bloques](figuras/curvas_final_finetune.png)

*Figura 7. Fine-tuning: la val accuracy llega a ~0,959 y el train a 0,987. Corté con EarlyStopping para no agrandar esa diferencia.*

---

## Paso 6. Evaluación y análisis

Reporto **accuracy** porque es lo que se pide en clasificación. Con `clothes` al 34 % no alcanza: para generalización miro el **F1 macro** (todas las clases pesan igual) y la **matriz de confusión** en test (2.328 imágenes que no vieron ni el entrenamiento ni la validación).

| Modelo | Accuracy test | F1 macro | F1 weighted |
| --- | ---: | ---: | ---: |
| Inicial (cabeza, backbone congelado) | 0,9429 | 0,9166 | 0,9428 |
| Final (misma cabeza + fine-tuning) | **0,9450** | **0,9203** | **0,9451** |

El 94,5 % de accuracy queda bastante por encima del ~68 % que en clase se asoció a entrenar una CNN desde cero con este volumen de datos. El F1 macro (~0,92) es un poco más bajo, y tiene sentido: `brown-glass`, `trash` y `green-glass` pesan lo mismo que `clothes` en el macro.

La mejora del modelo final es chica (+0,21 de accuracy, +0,37 de F1 macro), pero va en la dirección correcta. El baseline ya andaba bien; el fine-tuning lo afila, no lo rescata. En train llega a 0,987 y en validación a 0,959: hay un sobreajuste leve. EarlyStopping evitó que se fuera más.

![Matriz de confusión — modelo inicial](figuras/matriz_confusion_inicial.png)

*Figura 8. Matriz de confusión en test, arquitectura inicial.*

![Matriz de confusión — modelo final](figuras/matriz_confusion_final.png)

*Figura 9. Matriz de confusión en test del modelo final. La diagonal se sostiene en las 12 clases.*

**Lectura de la matriz final (test):**

La diagonal aguanta en las 12 clases (por ejemplo clothes 790 aciertos, shoes 291, biological 142). Los errores que más se ven no son al azar:

- **`plastic` ↔ `white-glass`:** 14 plásticos salieron como vidrio blanco y 7 al revés. Es el lío más claro: un envase PET transparente y un vidrio claro se parecen mucho en una foto.
- **`paper` ↔ `cardboard`:** 7 papeles como cartón y 4 al revés. Misma familia de fibra.
- **`clothes` → `shoes`:** 8 prendas como calzado.
- **`metal` → `plastic`:** 6 metales como plástico; suele pasar con envases brillantes.

`trash` suma 95 aciertos, pero sigue siendo la clase más mezclada. `battery` y `biological` se separan bien, que es lo que más importa si uno piensa en no tirar una pila al orgánico.

---

## Paso 7. Auditoría de IA responsable (clase 6)

**¿La arquitectura propuesta es adecuada para este problema considerando los datos disponibles? ¿Por qué sí o por qué no?**

Sí. El dato es imagen, hay 15.515 fotos y varias clases no llegan a 1.000 ejemplos. En ese escenario MobileNetV2 con cabeza Softmax y class weights encaja; una CNN desde cero, un MLP o una RNN no. El F1 macro de 0,92 en test acompaña esa decisión. La sonda, además, tiró abajo la cabeza más ancha y la aumentación: me quedé con lo que funcionó acá, no con la red más elaborada.

**¿Qué alternativa técnica propondrías en su lugar y por qué?**

El mismo esquema con ResNet50 o EfficientNetB0, si se quiere empujar un poco el techo y hay más GPU. YOLO no aplica: no hay cajas, hay una etiqueta por foto. Una GAN para `trash` sería mucho trabajo para este plazo. Un MLP sobre píxeles ignora que el dato es espacial.

**¿Qué riesgos técnicos, de costo o ético/sesgo no están siendo considerados?**

- **Técnico:** el test es con fotos limpias. En cinta sucia, con mala luz o con varios residuos en el mismo cuadro, va a bajar. El overfit del fine-tuning (0,987 train vs 0,959 val) también dice que no conviene descongelar más el backbone.
- **Costo:** las sondas y el reentrenamiento gastan cuota de Colab. Esto no está listo para una planta (haría falta cuantizar, probar cámara de verdad y, ojalá, un umbral para decir “no sé”).
- **Ético:** no hay sesgo demográfico. El problema es otro: usarlo como si certificara reciclaje. Lo peor que puede pasar es marcar `battery` como `trash`.
- **Operativo:** estas 12 clases no calzan con todos los colores de contenedor de cada municipio.

**Veredicto final del sistema en una sola frase.**

Es un clasificador de apoyo con transfer learning razonable para este dataset (F1 macro 0,92 en test); no reemplaza a una planta ni dice si el objeto se puede reciclar de verdad.

---

## Paso 8. Autocrítica y conclusiones

**Hardware.** Entrené en GPU de Colab. El baseline salió en 6,34 min; lo pesado fue encadenar sonda, reentrenamiento y fine-tuning sin que Colab cortara la sesión. La cuota diaria y que se duerma el navegador siguen siendo una limitación.

**Limitaciones.**

- Una foto, una etiqueta: si hay varios residuos en el cuadro, el modelo no los recorta (no es YOLO).
- `clothes` vs `brown-glass` está muy desbalanceado; el F1 macro cuenta mejor esa historia que la accuracy.
- A 224×224 se pierde detalle fino (grabados en vidrio, etiquetas).
- Estas fotos no son una planta real.
- Dejé el batch en **32** porque en la T4 no faltó memoria. No armé una grilla 16 vs 64: no me daba el tiempo de sesión. Sí comparé learning rate y optimizador (Adam 0,001 / 0,0001 y RMSprop 0,001).

**Experimentos que no funcionaron.**

- **Cabeza extendida + Adam 0,0001 + aumentación:** 0,896 en val, la peor sonda. Con solo 3 épocas, un LR tan chico y aumentación no le ganan a un extractor que ya venía de ImageNet.
- **Cabeza extendida + RMSprop 0,001 + aumentación:** 0,916, todavía debajo del baseline simple (0,945). El Dense(128) no hacía falta.
- **Fine-tuning más largo:** EarlyStopping cortó en la época 5. Si seguía, el hueco train/val (0,987 vs 0,959) se iba a agrandar. La mejora en test está, pero es chica. Lo que no anduvo fue “hacer la red más compleja”; lo que anduvo fue descongelar un rato el backbone.

**Conclusión.** Terminé con un MobileNetV2 adaptado, medido en test y con una iteración de arquitectura que se puede explicar. Sirve para mostrar el enfoque; no para certificar reciclaje.
