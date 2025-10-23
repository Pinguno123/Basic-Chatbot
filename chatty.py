import json
import nltk
import string
import pickle
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

# Inicializar el lematizador
lematizador = WordNetLemmatizer()

# Cargar el archivo de intenciones
with open("intenciones.json", "r", encoding="utf-8") as file:
    data = json.load(file)

# Preparar los datos
oraciones = []
etiquetas = []
respuestas = {}

for intencion in data["intenciones"]:
    for patron in intencion["patrones"]:
        # Tokenizar cada palabra en la oración
        tokens = nltk.word_tokenize(patron)
        oraciones.append(" ".join(tokens))
        etiquetas.append(intencion["etiqueta"])
    respuestas[intencion["etiqueta"]] = intencion["respuestas"]


# Preprocesamiento: lematización y eliminación de puntuación
def preproceso(oracion):
    oracion = oracion.lower()
    oracion = "".join([char for char in oracion if char not in string.punctuation])
    tokens = nltk.word_tokenize(oracion)
    tokens = [
        lematizador.lemmatize(word)
        for word in tokens
        if word not in nltk.corpus.stopwords.words("spanish")
    ]
    return " ".join(tokens)


oraciones_procesadas = [preproceso(oracion) for oracion in oraciones]

# Vectorización
vectorizar = TfidfVectorizer()
X = vectorizar.fit_transform(oraciones_procesadas)

# Codificar las etiquetas
le = LabelEncoder()
y = le.fit_transform(etiquetas)

# Entrenar el modelo
model = SVC(kernel="linear", probability=True)
model.fit(X, y)

# Guardar el modelo y los objetos necesarios
with open("model.pkl", "wb") as f:
    pickle.dump((vectorizar, le, model), f)

print("Modelo entrenado y guardado exitosamente.")
