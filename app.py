# Importa a biblioteca 'os' para interagir com o sistema operacional, como acessar variáveis de ambiente.
import os 
# Importa a função 'load_dotenv' da biblioteca 'dotenv' para carregar variáveis de ambiente de um arquivo .env.
from dotenv import load_dotenv
# Importa a classe 'Chroma' da biblioteca 'langchain_chroma' para usar o ChromaDB como um vetor store.
from langchain_chroma import Chroma
# Importa 'RecursiveCharacterTextSplitter' para dividir textos longos em pedaços menores (chunks).
from langchain.text_splitter import RecursiveCharacterTextSplitter
# Importa 'PyPDFLoader' para carregar e ler documentos no formato PDF.
from langchain_community.document_loaders import PyPDFLoader
# Importa 'OpenAIEmbeddings' para gerar embeddings (vetores numéricos) de textos usando a API da OpenAI.
from langchain_openai import OpenAIEmbeddings

# Carrega as variáveis de ambiente do arquivo .env para o sistema.
load_dotenv()

# Obtém o valor da variável de ambiente 'OPENAI_API_KEY', que é a chave de API da OpenAI.
api_key = os.getenv('OPENAI_API_KEY')

# Define o caminho para o arquivo PDF que será processado.
pdf_path = 'Guia prático de manejo de açaizais - CPAFAP2012Guiapraticodemanejoacaizais.pdf'

# Cria uma instância do PyPDFLoader para carregar o PDF especificado.
loader = PyPDFLoader(pdf_path)

# Carrega o conteúdo do PDF como uma lista de documentos.
docs = loader.load()

# Cria uma instância do RecursiveCharacterTextSplitter para dividir o texto.
# 'chunk_size=1000' define o tamanho máximo de cada pedaço de texto (em caracteres).
# 'chunk_overlap=200' define o número de caracteres que se sobrepõem entre pedaços consecutivos para manter o contexto.
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

# Divide os documentos carregados em pedaços (chunks) usando o text_splitter.
chunks = text_splitter.split_documents(documents=docs)

# Define o nome do diretório onde o banco de dados vetorial será armazenado de forma persistente.
persist_directory = 'db'

# Cria uma instância do OpenAIEmbeddings para gerar os vetores dos textos.
embedding = OpenAIEmbeddings()

# Cria o vector store usando o ChromaDB.
# 'documents=chunks' são os pedaços de texto a serem vetorizados e armazenados.
# 'embedding=embedding' é a função de embedding a ser usada.
# 'persist_directory=persist_directory' especifica o diretório para salvar o banco de dados.
# 'collection_name='pdf'' define um nome para a coleção de documentos no banco de dados.
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    persist_directory=persist_directory,
    collection_name='pdf',
)