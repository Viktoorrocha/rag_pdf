# Importa a função 'load_dotenv' para carregar variáveis de ambiente de um arquivo .env.
from dotenv import load_dotenv
# Importa a biblioteca 'os' para interagir com o sistema operacional.
import os
# Importa a função para criar uma cadeia de recuperação (retrieval chain).
from langchain.chains.retrieval import create_retrieval_chain 
# Importa a função para criar uma cadeia que "recheia" (stuff) documentos em um prompt.
from langchain.chains.combine_documents import create_stuff_documents_chain
# Importa a classe 'Chroma' para carregar um banco de dados vetorial existente.
from langchain_chroma import Chroma 
# Importa 'ChatPromptTemplate' para criar templates de prompt para modelos de chat.
from langchain_core.prompts import ChatPromptTemplate
# Importa 'ChatOpenAI' para usar os modelos de chat da OpenAI e 'OpenAIEmbeddings' para a função de embedding.
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Carrega as variáveis de ambiente do arquivo .env.
load_dotenv()

# Obtém a chave da API da OpenAI a partir das variáveis de ambiente.
api_key = os.getenv('OPENAI_API_KEY')

# Inicializa o modelo de chat da OpenAI, especificamente o "gpt-3.5-turbo".
model = ChatOpenAI(api_key=api_key, model="gpt-4")

# Define o diretório onde o banco de dados vetorial está armazenado.
persist_directory = 'db'
# Cria uma instância da função de embedding da OpenAI.
embedding = OpenAIEmbeddings()

# Carrega o banco de dados vetorial Chroma que foi previamente criado e persistido.
# 'persist_directory' aponta para a localização do banco de dados.
# 'embedding_function' é a mesma função usada para criar os vetores.
# 'collection_name' é o nome da coleção de documentos no banco de dados.
vector_store = Chroma(
    persist_directory=persist_directory,
    embedding_function=embedding,
    collection_name='pdf'
)

# Cria um 'retriever' a partir do banco de dados vetorial para buscar informações.
retriever = vector_store.as_retriever()

# Define o prompt do sistema que instrui o modelo sobre como usar o contexto.
# A variável '{context}' será preenchida com os documentos recuperados.
system_prompt = '''
Use o contexto para responder as perguntas.
Contexto: {context}
'''

# Cria um template de prompt de chat a partir de uma lista de mensagens.
prompt = ChatPromptTemplate.from_messages(
    [
        # A primeira mensagem é uma instrução do sistema.
        ('system', system_prompt),
        # A segunda mensagem é a entrada (pergunta) do usuário.
        ('human', '{input}')
    ]
)

# Cria uma cadeia para processar os documentos recuperados (stuff chain).
# Esta cadeia pega uma lista de documentos, os insere no prompt e chama o modelo de linguagem.
question_answer_chain = create_stuff_documents_chain(
    llm=model,
    prompt=prompt,
)

# Cria a cadeia de recuperação principal.
# Esta cadeia primeiro usa o 'retriever' para buscar documentos e depois os passa
# para a 'question_answer_chain' para gerar a resposta.
chain = create_retrieval_chain(
    retriever=retriever,
    combine_docs_chain=question_answer_chain,
)

# Define a pergunta a ser feita ao sistema.
query = "Quais os tipos de açaizais?"

# Invoca a cadeia com a pergunta.
# A entrada é um dicionário onde a chave 'input' corresponde à variável no prompt.
response = chain.invoke(
    {
        'input': query
    },
)

# Imprime a resposta completa retornada pela cadeia.
print(response)