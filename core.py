# Importa a função 'load_dotenv' para carregar variáveis de ambiente de um arquivo .env.
from dotenv import load_dotenv
# Importa a biblioteca 'os' para interagir com o sistema operacional.
import os
# Importa 'hub' da biblioteca 'langchain' para baixar prompts pré-configurados.
from langchain import hub
# Importa a classe 'Chroma' para interagir com o banco de dados vetorial ChromaDB.
from langchain_chroma import Chroma
# Importa 'RunnablePassthrough' para passar entradas através da cadeia de processamento.
from langchain_core.runnables import RunnablePassthrough
# Importa 'StrOutputParser' para formatar a saída final da cadeia como uma string.
from langchain_core.output_parsers import StrOutputParser
# Importa 'ChatOpenAI' para interagir com os modelos de chat da OpenAI e 'OpenAIEmbeddings' para gerar embeddings.
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
# Importa 'PyPDFLoader' para carregar documentos PDF (embora o ideal seja usar o banco de dados já criado).
from langchain_community.document_loaders import PyPDFLoader
# Importa 'RecursiveCharacterTextSplitter' para dividir textos em pedaços.
from langchain_text_splitters import RecursiveCharacterTextSplitter 

# Carrega as variáveis de ambiente do arquivo .env.
load_dotenv()

# Obtém a chave da API da OpenAI a partir das variáveis de ambiente.
api_key = os.getenv('OPENAI_API_KEY')

# Verifica se a chave da API foi encontrada; se não, lança um erro.
if not api_key:
    raise ValueError("A chave da API da OpenAI não foi encontrada. Verifique seu arquivo .env")

# Inicializa o modelo de chat da OpenAI, especificamente o "gpt-4".
model = ChatOpenAI(api_key=api_key, model="gpt-4")

# --- Bloco de código para carregar e processar o PDF ---
# Este bloco recria o banco de dados em memória a cada execução.
# O ideal seria carregar o banco de dados persistente criado pelo 'app.py'.
pdf_path = 'Guia prático de manejo de açaizais - CPAFAP2012Guiapraticodemanejoacaizais.pdf'
loader = PyPDFLoader(pdf_path)
docs = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents=docs)
embedding = OpenAIEmbeddings()
vector_store = Chroma.from_documents(documents=chunks, embedding=embedding, collection_name='manejo_acaizais')
# --- Fim do bloco de recriação do banco de dados ---

# Cria um 'retriever' a partir do vector store para buscar documentos relevantes.
retriever = vector_store.as_retriever()

# Baixa um prompt pré-configurado para RAG (Retrieval-Augmented Generation) do LangChain hub.
prompt = hub.pull('rlm/rag-prompt')

# Define a cadeia de RAG (RAG chain) usando a LangChain Expression Language (LCEL).
rag_chain = (
    {
        # O 'context' é preenchido com os documentos retornados pelo 'retriever'.
        'context': retriever,
        # A 'question' é a pergunta do usuário, passada diretamente.
        'question': RunnablePassthrough(),
    }
    # O dicionário com 'context' e 'question' é passado para o prompt.
    | prompt
    # O prompt preenchido é passado para o modelo de linguagem.
    | model
    # A saída do modelo é processada pelo 'StrOutputParser' para retornar uma string limpa.
    | StrOutputParser()
)

# Inicia um loop infinito para receber perguntas do usuário.
try:
    while True:
        # Solicita que o usuário digite uma pergunta.
        question = input('Digite sua pergunta: ')
        # Invoca a cadeia de RAG com a pergunta e armazena a resposta.
        response = rag_chain.invoke(question)
        # Imprime a resposta no console.
        print(response)
# Permite que o usuário saia do loop pressionando Ctrl+C.
except KeyboardInterrupt:
    exit()