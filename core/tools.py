import subprocess
import os
import json
import urllib.request
import urllib.error

AVAILABLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "讀取指定路徑的檔案內容 (Reads the content of a file from the local file system.)",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string", "description": "檔案的絕對或相對路徑"}
                },
                "required": ["filepath"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "建立或覆寫檔案內容 (Writes content to a file, creating it if it doesn't exist, overwriting if it does.)",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string", "description": "檔案路徑"},
                    "content": {"type": "string", "description": "要寫入的檔案內容"}
                },
                "required": ["filepath", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "列出指定目錄底下的檔案與資料夾 (Lists contents of a directory.)",
            "parameters": {
                "type": "object",
                "properties": {
                    "dirpath": {"type": "string", "description": "目錄路徑，預設可使用 '.' 表示當前目錄"}
                },
                "required": ["dirpath"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "使用 grep 搜尋檔案內容或關鍵字 (Searches for a pattern in files using grep.)",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "要搜尋的正則表達式或關鍵字"},
                    "dirpath": {"type": "string", "description": "要搜尋的目錄路徑"}
                },
                "required": ["pattern", "dirpath"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "python_repl",
            "description": "執行一段 Python 程式碼並回傳結果 (Executes a Python script in a sandbox and returns stdout/stderr.)",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "要執行的 Python 程式碼字串"}
                },
                "required": ["code"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_url",
            "description": "讀取指定網址的純文字內容 (Fetches text content from a URL via HTTP request.)",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "網址 (e.g. https://example.com)"}
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "execute_command",
            "description": "執行終端機指令並回傳輸出結果 (Executes a shell command and returns the output.)",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "要執行的 bash 終端機指令"}
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_chat_history",
            "description": "讀取系統的全域對話歷史紀錄。當使用者提到你未參與的對話或你不清楚的上下文時，使用此工具來檢索其他 Agent 的對話紀錄。(Reads the global chat history of the system, useful when asked about past context you don't know)",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_agent": {"type": "string", "description": "(可選) 指定要讀取哪個 Agent 的發言，例如 'qwen'，若不指定則回傳全域近期對話"},
                    "limit": {"type": "integer", "description": "讀取最近的 N 筆訊息，預設為 10"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "使用搜尋引擎搜尋網際網路資訊 (Searches the web to find recent news or information).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜尋關鍵字"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_pdf",
            "description": "讀取本地 PDF 檔案內容 (Reads text from a local PDF file).",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string", "description": "PDF 檔案的絕對或相對路徑"},
                    "start_page": {"type": "integer", "description": "起始頁碼 (從 0 開始)"},
                    "end_page": {"type": "integer", "description": "結束頁碼 (包含)"}
                },
                "required": ["filepath"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_image",
            "description": "使用光學辨識(OCR)讀取圖片中的文字 (Extracts text from an image file).",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string", "description": "圖片檔案的絕對或相對路徑 (支援 png, jpg 等)"}
                },
                "required": ["filepath"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "query_sqlite",
            "description": "對本地 SQLite 資料庫執行 SELECT 查詢並回傳結果 (Executes a SELECT query on a local SQLite database).",
            "parameters": {
                "type": "object",
                "properties": {
                    "db_path": {"type": "string", "description": "SQLite 資料庫的檔案路徑 (.db 檔)"},
                    "query": {"type": "string", "description": "SQL 查詢指令 (僅限 SELECT)"}
                },
                "required": ["db_path", "query"]
            }
        }
    }
]

def execute_tool(name: str, arguments: dict, context_kwargs: dict = None) -> str:
    """根據工具名稱與參數執行本地操作"""
    context_kwargs = context_kwargs or {}
    try:
        if name == "read_chat_history":
            state = context_kwargs.get("global_state")
            if not state:
                return "Error: global_state is not available."
            
            target_agent = arguments.get("target_agent")
            limit = arguments.get("limit", 10)
            
            msgs = state.messages
            if target_agent:
                msgs = [m for m in msgs if m.sender == target_agent or target_agent in m.recipients]
            
            msgs = msgs[-limit:]
            if not msgs:
                return "No chat history found."
                
            output = []
            for m in msgs:
                output.append(f"[{m.timestamp.strftime('%H:%M:%S')}] {m.sender} -> {', '.join(m.recipients)}: {m.content}")
            return "\n".join(output)

        elif name == "read_file":
            filepath = arguments.get("filepath")
            if not filepath: return "Error: filepath is required."
            if not os.path.exists(filepath): return f"Error: File '{filepath}' does not exist."
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
                if len(content) > 10000:
                    return content[:10000] + "\n...[Content truncated due to length]..."
                return content

        elif name == "write_file":
            filepath = arguments.get("filepath")
            content = arguments.get("content")
            if not filepath or content is None: return "Error: filepath and content are required."
            os.makedirs(os.path.dirname(os.path.abspath(filepath)) or '.', exist_ok=True)
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            return f"Successfully wrote {len(content)} characters to {filepath}."

        elif name == "list_dir":
            dirpath = arguments.get("dirpath", ".")
            if not os.path.exists(dirpath): return f"Error: Directory '{dirpath}' does not exist."
            if not os.path.isdir(dirpath): return f"Error: '{dirpath}' is not a directory."
            
            items = []
            for item in os.listdir(dirpath):
                full_path = os.path.join(dirpath, item)
                item_type = "DIR" if os.path.isdir(full_path) else "FILE"
                items.append(f"[{item_type}] {item}")
            return "\n".join(items) if items else "(Empty directory)"

        elif name == "grep_search":
            pattern = arguments.get("pattern")
            dirpath = arguments.get("dirpath")
            if not pattern or not dirpath: return "Error: pattern and dirpath are required."
            
            cmd = f"grep -rn '{pattern}' '{dirpath}'"
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
            output = result.stdout
            if not output and result.returncode != 0 and result.stderr:
                output = f"Error: {result.stderr}"
            if not output: return "No matches found."
            if len(output) > 10000: return output[:10000] + "\n...[Output truncated]..."
            return output

        elif name == "python_repl":
            code = arguments.get("code")
            if not code: return "Error: code is required."
            
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                temp_path = f.name
            
            try:
                result = subprocess.run(["python", temp_path], capture_output=True, text=True, timeout=30)
                output = result.stdout
                if result.stderr:
                    output += f"\n[STDERR]\n{result.stderr}"
                if not output.strip(): return "Code executed successfully with no output."
                if len(output) > 10000: return output[:10000] + "\n...[Output truncated]..."
                return output.strip()
            finally:
                os.remove(temp_path)

        elif name == "search_web":
            query = arguments.get("query")
            if not query: return "Error: query is required."
            try:
                from duckduckgo_search import DDGS
                results = DDGS().text(query, max_results=5)
                if not results: return "No results found."
                
                output = []
                for idx, r in enumerate(results):
                    output.append(f"{idx+1}. {r.get('title')}\n   URL: {r.get('href')}\n   Snippet: {r.get('body')}")
                return "\n\n".join(output)
            except Exception as e:
                return f"Error searching web: {str(e)}"

        elif name == "read_url":
            url = arguments.get("url")
            if not url: return "Error: url is required."
            try:
                import httpx
                from bs4 import BeautifulSoup
                with httpx.Client(timeout=15, follow_redirects=True) as client:
                    response = client.get(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
                    response.raise_for_status()
                    
                soup = BeautifulSoup(response.text, 'html.parser')
                for element in soup(["script", "style", "nav", "footer", "header", "aside"]):
                    element.decompose()
                
                text = soup.get_text(separator='\n', strip=True)
                lines = [line.strip() for line in text.split('\n') if line.strip()]
                clean_text = '\n'.join(lines)
                
                if len(clean_text) > 8000:
                    return clean_text[:8000] + "\n...[Content truncated]..."
                return clean_text
            except Exception as e:
                return f"Error fetching URL: {str(e)}"

        elif name == "read_pdf":
            filepath = arguments.get("filepath")
            if not filepath: return "Error: filepath is required."
            if not os.path.exists(filepath): return f"Error: File not found at {filepath}"
            try:
                import pypdf
                reader = pypdf.PdfReader(filepath)
                start = arguments.get("start_page", 0)
                end = arguments.get("end_page", len(reader.pages) - 1)
                
                text_content = []
                for i in range(start, min(end + 1, len(reader.pages))):
                    page = reader.pages[i]
                    text_content.append(f"--- Page {i} ---\n{page.extract_text()}")
                
                output = "\n".join(text_content)
                if len(output) > 8000:
                    return output[:8000] + "\n...[Content truncated]..."
                return output
            except Exception as e:
                return f"Error reading PDF: {str(e)}"

        elif name == "read_image":
            filepath = arguments.get("filepath")
            if not filepath: return "Error: filepath is required."
            if not os.path.exists(filepath): return f"Error: File not found at {filepath}"
            try:
                from PIL import Image
                import pytesseract
                img = Image.open(filepath)
                # 支援繁體中文與英文辨識
                text = pytesseract.image_to_string(img, lang='eng+chi_tra')
                if not text.strip():
                    return "No text detected in the image."
                if len(text) > 8000:
                    return text[:8000] + "\n...[Content truncated]..."
                return text
            except Exception as e:
                return f"Error reading image: {str(e)}"

        elif name == "query_sqlite":
            db_path = arguments.get("db_path")
            query = arguments.get("query")
            if not db_path or not query: return "Error: db_path and query are required."
            if not os.path.exists(db_path): return f"Error: Database file not found at {db_path}"
            
            # 安全防護：只允許唯讀的 SELECT 指令
            if not query.strip().upper().startswith("SELECT"):
                return "Error: Security block. Only SELECT queries are permitted."
                
            try:
                import sqlite3
                conn = sqlite3.connect(db_path)
                cursor = conn.cursor()
                cursor.execute(query)
                rows = cursor.fetchmany(50)  # 限制回傳筆數以保護 Token
                col_names = [description[0] for description in cursor.description]
                
                if not rows: return "Query executed successfully, but returned 0 rows."
                
                output = [ " | ".join(col_names), "-" * 40 ]
                for row in rows:
                    output.append(" | ".join(str(item) for item in row))
                    
                conn.close()
                return "\n".join(output)
            except Exception as e:
                return f"Error querying database: {str(e)}"

        elif name == "execute_command":
            command = arguments.get("command")
            if not command: return "Error: command is required."
            
            result = subprocess.run(
                command, 
                shell=True, 
                capture_output=True, 
                text=True,
                timeout=30
            )
            output = result.stdout
            if result.stderr:
                output += f"\n[STDERR]\n{result.stderr}"
            
            output = output.strip()
            if not output: return "Command executed successfully with no output."
            if len(output) > 10000: return output[:10000] + "\n...[Output truncated due to length]..."
            return output

        else:
            return f"Error: Tool '{name}' not found."
            
    except subprocess.TimeoutExpired:
        return "Error: Execution timed out after 30 seconds."
    except Exception as e:
        return f"Error executing tool {name}: {str(e)}"
