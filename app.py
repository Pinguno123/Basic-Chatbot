from datetime import datetime
import json
import pickle
import random
import re
import string

import mariadb
import nltk
from flask import Flask, jsonify, render_template, request
from nltk.stem import WordNetLemmatizer

# Variables para almacenar datos de reserva
temporal_reserva = {"numero_personas": None, "fecha": None, "hora": None}


def crear_conexion():
    """Crear una conexion con la base de datos."""
    try:
        conexion = mariadb.connect(
            host="localhost",
            database="restaurante",
            user="root",
            password="",
        )
        print("Conexion exitosa a la base de datos")
        return conexion
    except mariadb.Error as e:
        print(f"Error: {e}")
        return None


def extraer_datos(mensaje):
    """Extraer datos de numero de personas, fecha y hora desde el mensaje."""
    numero_personas_match = re.search(
        r"(\d+)\s*(personas?|invitados?)", mensaje, re.IGNORECASE
    )
    fecha_match = re.search(r"(\d{1,2})[-/](\d{1,2})[-/](\d{4}|\d{2})", mensaje)
    hora_match = re.search(r"(\d{1,2}:\d{2}(?:\s*[APap][Mm]\.?)?)", mensaje)

    numero_personas = (
        int(numero_personas_match.group(1)) if numero_personas_match else None
    )

    fecha = None
    if fecha_match:
        dia, mes, anio = fecha_match.groups()
        fecha_str = f"{dia}-{mes}-{anio}"
        try:
            if len(anio) == 2:
                fecha = datetime.strptime(fecha_str, "%d-%m-%y").date()
            else:
                fecha = datetime.strptime(fecha_str, "%d-%m-%Y").date()
        except ValueError:
            fecha = None

    hora = None
    if hora_match:
        hora_str = hora_match.group().lower().replace(".", "").strip()
        try:
            if "am" in hora_str or "pm" in hora_str:
                hora = datetime.strptime(hora_str, "%I:%M %p").time()
            else:
                hora = datetime.strptime(hora_str, "%H:%M").time()
        except ValueError:
            hora = None

    return {
        "numero_personas": numero_personas,
        "fecha": fecha,
        "hora": hora,
    }


# Inicializar Flask
app = Flask(__name__)

# Inicializar el lematizador
lematizador = WordNetLemmatizer()

# Cargar el modelo y los objetos necesarios
with open("model.pkl", "rb") as f:
    vectorizar, le, model = pickle.load(f)

# Cargar las respuestas desde el archivo JSON
with open("intenciones.json", "r", encoding="utf-8") as file:
    data = json.load(file)


def preprocesar(oracion):
    """Normalizar el texto eliminando puntuacion y stopwords."""
    oracion = oracion.lower()
    oracion = "".join(char for char in oracion if char not in string.punctuation)
    tokens = nltk.word_tokenize(oracion)

    tokens = [
        lematizador.lemmatize(word)
        for word in tokens
        if word not in nltk.corpus.stopwords.words("spanish")
    ]
    return " ".join(tokens)


def verificar_disponibilidad(conexion, fecha, hora):
    """Comprobar si hay disponibilidad para la fecha y hora solicitadas."""
    cursor = conexion.cursor()
    consulta = "SELECT COUNT(*) FROM reservas WHERE fecha = %s AND hora = %s"
    cursor.execute(consulta, (fecha, hora))
    resultado = cursor.fetchone()

    return resultado[0] < 2


def insertar_reserva(conexion, nombre_cliente, numero_personas, fecha, hora):
    """Insertar una reserva en la base de datos."""
    cursor = conexion.cursor()
    consulta = """
        INSERT INTO reservas (nombre_cliente, numero_personas, fecha, hora)
        VALUES (%s, %s, %s, %s)
    """
    cursor.execute(consulta, (nombre_cliente, numero_personas, fecha, hora))
    conexion.commit()


def obtener_respuesta(entrada_usuario):
    """Obtener la respuesta del chatbot en funcion del mensaje recibido."""
    global temporal_reserva

    entrada_procesada = preprocesar(entrada_usuario)
    X = vectorizar.transform([entrada_procesada])
    confianza = model.predict_proba(X)[0]
    max_conf_index = confianza.argmax()
    max_conf = confianza[max_conf_index]
    etiqueta = le.inverse_transform([max_conf_index])[0]

    print(f"Confianza: {max_conf}, Etiqueta: {etiqueta}")

    if max_conf < 0.4:
        return (
            "Lo siento, no entendi lo que quisiste decir. "
            "Podrias reformular tu mensaje?"
        )

    if etiqueta in ["personas", "fecha", "hora"]:
        datos = extraer_datos(entrada_usuario)
        for key, value in datos.items():
            if value:
                temporal_reserva[key] = value

        if all(temporal_reserva.values()):
            conexion = crear_conexion()
            if not conexion:
                return "Hubo un problema con la conexion a la base de datos."

            if verificar_disponibilidad(
                conexion, temporal_reserva["fecha"], temporal_reserva["hora"]
            ):
                insertar_reserva(
                    conexion,
                    "Cliente",
                    temporal_reserva["numero_personas"],
                    temporal_reserva["fecha"],
                    temporal_reserva["hora"],
                )
                respuesta = (
                    f"La reserva para {temporal_reserva['numero_personas']} personas "
                    f"el {temporal_reserva['fecha']} a las {temporal_reserva['hora']} ha sido confirmada."
                )
                temporal_reserva = {
                    "numero_personas": None,
                    "fecha": None,
                    "hora": None,
                }
                return respuesta
            return "Lo siento, no hay disponibilidad para esa fecha y hora."

        if (
            temporal_reserva["numero_personas"] is not None
            and temporal_reserva["fecha"] is None
            and temporal_reserva["hora"] is None
        ):
            return (
                f"Entiendo. El numero de personas es: {temporal_reserva['numero_personas']}. "
                "Solo necesito el resto de los datos para completar la reserva."
            )

        if temporal_reserva["fecha"] is not None and temporal_reserva["hora"] is None:
            return (
                f"Gracias. La fecha dada es: {temporal_reserva['fecha']}. "
                "Solo necesito el resto de los datos para completar la reserva."
            )

        if temporal_reserva["hora"] is not None:
            return (
                f"Gracias. La hora dada es: {temporal_reserva['hora']}. "
                "Solo necesito el resto de los datos para completar la reserva."
            )

    for intencion in data["intenciones"]:
        if intencion["etiqueta"] == etiqueta:
            return random.choice(intencion["respuestas"])

    return "Lo siento, no tengo una respuesta para esa solicitud."


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json.get("mensaje")
    respuesta = obtener_respuesta(user_input)
    return jsonify({"respuesta": respuesta})


if __name__ == "__main__":
    app.run(debug=True)
