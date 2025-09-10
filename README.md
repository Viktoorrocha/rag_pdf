# Projeto de Estudo: RAG com PDF e CSV

Este é um pequeno projeto desenvolvido como um exercício prático para aprender e implementar a técnica de **RAG (Retrieval-Augmented Generation)**. O foco é carregar documentos (PDFs e CSVs), processá-los e usar um modelo de linguagem para responder perguntas baseadas em seu conteúdo.

## Visão Geral

A ideia central do RAG é enriquecer o prompt enviado a um modelo de linguagem (como o GPT) com um contexto relevante obtido de uma base de conhecimento. Neste projeto, a base de conhecimento é criada a partir de um documento.

O fluxo de trabalho é o seguinte:
1.  **Carregar**: Um documento (PDF ou CSV) é carregado.
2.  **Dividir**: O texto do documento é dividido em pedaços menores (chunks).
3.  **Vetorizar**: Cada pedaço é transformado em um vetor numérico (embedding) usando um modelo da OpenAI.
4.  **Armazenar**: Os vetores são armazenados em um banco de dados vetorial (ChromaDB).
5.  **Recuperar e Gerar**: Quando o usuário faz uma pergunta, o sistema primeiro busca os vetores mais relevantes no banco de dados e, em seguida, envia o texto correspondente junto com a pergunta para o modelo de linguagem, que gera a resposta final.

## Tecnologias Utilizadas

- **Python**
- **LangChain**: Framework principal para orquestrar as etapas do processo de RAG.
- **OpenAI**: Utilizado para gerar os embeddings e para o modelo de chat (GPT-3.5/4).
- **ChromaDB**: Banco de dados vetorial para armazenar e buscar os embeddings de forma eficiente.
- **python-dotenv**: Para gerenciar a chave da API da OpenAI em um arquivo `.env`.

## Estrutura do Projeto

- `.env`: Arquivo para armazenar sua chave da API da OpenAI (`OPENAI_API_KEY`).
- `app.py`: Script que carrega o **PDF** sobre manejo de açaizais, o processa e cria um banco de dados vetorial persistente no diretório `db/` com a coleção "pdf".
- `argon.py`: Script que carrega o arquivo **carros.csv**, o processa e cria/atualiza o banco de dados vetorial na coleção "carros".
- `core.py`: Implementa um chat interativo no terminal que responde perguntas sobre o PDF. **Atenção**: Este script recria o banco de dados em memória a cada execução, em vez de usar o que foi salvo pelo `app.py`.
- `uno.py`: Exemplo de como carregar o banco de dados vetorial **persistente** (criado pelo `app.py`) e responder a uma única pergunta sobre o PDF.
- `Guia prático de manejo de açaizais...pdf`: Documento PDF usado como exemplo.
- `carros.csv`: Arquivo CSV usado como exemplo.
- `db/`: Diretório onde o ChromaDB armazena os dados persistentes.

## Como Executar

1.  **Instale as dependências**:
    Certifique-se de ter as bibliotecas necessárias instaladas. Você pode criar um arquivo `requirements.txt` e instalar com `pip install -r requirements.txt`.

2.  **Configure sua API Key**:
    - Crie um arquivo chamado `.env` na raiz do projeto.
    - Adicione sua chave da API da OpenAI a este arquivo:
      ```
      OPENAI_API_KEY='sua-chave-secreta-da-openai-aqui'
      ```

3.  **Crie o Banco de Dados Vetorial**:
    - Para criar o banco de dados a partir do PDF, execute:
      ```bash
      python app.py
      ```
    - Para criar o banco de dados a partir do CSV, execute:
      ```bash
      python argon.py
      ```

4.  **Faça perguntas sobre os documentos**:
    - Para iniciar um chat interativo sobre o PDF (recriando o DB em memória):
      ```bash
      python core.py
      ```
    - Para fazer uma pergunta específica ao PDF usando o banco de dados já salvo:
      ```bash
      python uno.py
      ```
