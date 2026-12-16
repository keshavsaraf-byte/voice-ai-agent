import os

# The tests call the app without signing in, whatever the local .env says (load_dotenv never
# overrides a variable that is already set).
os.environ["APP_PASSWORD"] = ""
