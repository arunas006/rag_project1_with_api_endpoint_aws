import importlib.metadata
packages = [
"fastapi",
"uvicorn",
"python-multipart",
"langchain",
"langchain-openai",
"langchain-qdrant",
"langchain-community",
"langchain-text-splitters",
"qdrant-client",
"pypdf",
"python-docx",
"pydantic",
"pydantic-settings",
"python-dotenv",
"structlog",
"langsmith",
"httpx",
"datasets",
"ragas"
    ]
for pkg in packages:
    try:
        version = importlib.metadata.version(pkg)
        print(f"{pkg}=={version}")
    except importlib.metadata.PackageNotFoundError:
        print(f"{pkg} (not installed)")