import pyttsx3
import speech_recognition as sr
from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Configuración
listener = sr.Recognizer()
engine = pyttsx3.init()

# Archivos TXT por semestre
semestres = {
    "tercero": [
        "Generadores y Transformadores.txt", 
        "Circuitos Rectificadores.txt",
        "Instalaciones Eléctricas Residenciales.txt",
        "Medición de Parámetros Eléctricos y Físicos.txt"],

    "cuarto": [
        "Ahorro de energía.txt",
        "Sistemas Digitales.txt",
        "Instalaciones Eléctricas Industriales.txt",

        ],
    "quinto": [
        "Electrónica de Potencia.txt",
        "Sensores y Transductores.txt",
        "Microcontroladores.txt",
        "Mantenimiento Eléctrico Industrial.txt"
        ],
    "sexto": [
        "Automatización de Procesos.txt",
        "Electroneumatica.txt",
        "Controladores Lógicos Programables.txt",
        "Electrohidráulica.txt"
            ]
}

# TTS
def hablar(texto):
    engine.say(texto)
    engine.runAndWait()

def decir(text):
    hablar(text)
    print(text)

# STT
def take_command(prompt="Di algo..."):
    try:
        with sr.Microphone() as source:
            print("Listening...")
            print(prompt)
            hablar(prompt)
            voice = listener.listen(source)
            command = listener.recognize_google(voice, language="es-ES")
            return command.lower()
    except Exception as e:
        print(f"Error al escuchar: {e}")
        return ""

# Mostrar semestres disponibles
def mostrarSemestre():
    for s in semestres.keys():
        decir(s)

# Mostrar materias por semestre
def mostrarArchivos(lista_materias):
    for f in lista_materias:
        materia = f.replace(".txt", "")
        decir("- " + materia)

# Obtener archivos por semestre
def archivosporSemestre(semestre):
    materias = semestres.get(semestre, [])
    if materias:
        mostrarArchivos(materias)
    else:
        decir("No encontré materias para ese semestre.")

# Cargar textos desde archivo
def cargar_textos(nombre_archivo):
    try:
        with open(nombre_archivo, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        print("Archivo no encontrado")
        hablar("No encontré el archivo")
        return ""

# Crear vectorstore
def crear_vectorstore(texto):
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=500)
    docs = splitter.create_documents([texto])
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.from_documents(docs, embeddings)
    return db

# Buscar materia por coincidencia
def buscar_materia(nombre_usuario, lista_archivos):
    nombre_usuario = nombre_usuario.lower()
    for archivo in lista_archivos:
        nombre_archivo = archivo.replace(".txt", "").lower()
        if nombre_usuario in nombre_archivo or nombre_archivo in nombre_usuario:
            return archivo
    return None

# Detectar semestre con tolerancia
def detectar_semestre():
    intentos = 3
    while intentos > 0:
        entrada = take_command("¿De qué semestre quieres obtener tus materias? Puedes decir: tercero, cuarto, quinto o sexto").lower()
        print(f"Entrada detectada: {entrada}")

        for clave in semestres.keys():
            if clave in entrada:
                return clave

        decir("No entendí el semestre. Por favor, intenta de nuevo.")
        intentos -= 1
    return None

# MAIN
def main():
    decir("Hola, soy NovaTalk, tu Asistente Virtual de Automatización y Control Eléctrico del CET 1")
    decir("Estos son tus semestres disponibles:")
    mostrarSemestre()

    semestre = detectar_semestre()
    if not semestre:
        decir("No se pudo detectar el semestre. Cerrando asistente.")
        return

    decir(f"Estas son tus materias del semestre {semestre}")
    archivosporSemestre(semestre)

    nombre_archivo = None
    while not nombre_archivo:
        nombre = take_command("¿De qué materia quieres obtener información? Puedes decir solo una palabra clave.").strip()
        if "salir" in nombre or "cancelar" in nombre:
            decir("Saliendo del asistente.")
            return

        nombre_archivo = buscar_materia(nombre, semestres[semestre])
        if not nombre_archivo:
            decir("No encontré esa materia, intenta con otra.")

    texto = cargar_textos(nombre_archivo)
    if not texto:
        return

    db = crear_vectorstore(texto)

    while True:
        pregunta = take_command("Haz tu pregunta sobre la materia.")
        if not pregunta:
            decir("No entendí, intenta de nuevo.")
            continue

        print(f"Pregunta: {pregunta}")
        resultados = db.similarity_search(pregunta, k=3)
        respuesta = "\n".join([res.page_content.strip() for res in resultados])

        print(f"\nAsistente: {respuesta}")
        hablar(respuesta)

        continuar = take_command("¿Necesitas más ayuda?").strip()
        if "no" in continuar or "gracias" in continuar:
            hablar("Gracias por usar NovaTalk. Hasta pronto.")
            break
        else:
            hablar("Muy bien, dime tu siguiente pregunta.")

# Ejecutar
if __name__ == "__main__":
    main()
