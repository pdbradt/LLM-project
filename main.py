import os, sys, time
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

print("DEBUG: entered module"); sys.stdout.flush()

from dotenv import load_dotenv
from google import genai
from google.genai import types, errors as genai_errors
from functions.get_files_info import get_files_info, schema_get_files_info
from functions.write_file import write_file, schema_write_file
from functions.get_file_content import get_file_content, schema_get_file_content
from functions.run_python_file import run_python_file, schema_run_python_file
from functions.call_function import call_function

load_dotenv()

print(f"DEBUG: key set? {bool(os.environ.get('GEMINI_API_KEY'))}")
sys.stdout.flush()
api_key = os.environ.get("GEMINI_API_KEY")

print("DEBUG: creating client"); sys.stdout.flush()
client = genai.Client(api_key=api_key)
print("DEBUG: client created"); sys.stdout.flush()

def _parse_retry_delay(details):
    for d in details or []:
        if d.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
            delay = d.get("retryDelay", "")
            # format like "32s" or "1.5s"
            try:
                return float(delay.rstrip("s"))
            except:
                return None
    return None


def main(user_prompt, verbose_flag):
    print("Hello from llm-project!")
    print()
    sys.stdout.flush()

    messages = [
        types.Content(role="user", parts=[types.Part(text=user_prompt)]),
    ]

    available_functions = types.Tool(
        function_declarations=[
            schema_get_files_info, schema_write_file, schema_get_file_content, schema_run_python_file
        ]
    )

    system_prompt = """
    You are a helpful AI coding agent.

    When a user asks about the project, do not ask the user for paths. First call get_files_info('./'), then call get_file_content on files you discover.

    When a user asks you to run a Python file, use the run_python_file function.
    When a user asks for file contents, use the get_file_content function.
    When a user asks to list files, use the get_files_info function.
    When a user asks to write/create files, use the write_file function.

    You MUST use the appropriate function calls for these requests. Do not ask for clarification.

    All paths you provide should be relative to the working directory. You do not need to specify the working directory in your function calls as it is automatically injected for security reasons.
    """

    i = 0
    tries = 0
    response = None
    while i < 20:
        try:
            print("DEBUG: calling generate_content...")
            sys.stdout.flush()
            start = time.time()
            response = client.models.generate_content(
                model='gemini-2.0-flash-001', 
                contents=messages, 
                config=types.GenerateContentConfig(
                    tools=[available_functions], 
                    system_instruction=system_prompt,
                    temperature=0.0  # Make it more deterministic
                ),
            )
            print("DEBUG: got response")
            if time.time() - start > 30:
                print("DEBUG: call exceeded 30s"); return
            sys.stdout.flush()

            tries = 0
            i += 1

            print(f"DEBUG: candidates={len(response.candidates or [])}, fn_calls={len(response.function_calls or [])}")

            for cand in response.candidates or []:
                messages.append(cand.content)

            if not response.candidates and not response.function_calls:
                print("Final response:\n")
                break

            if response.function_calls:
                for fc in response.function_calls:
                    print(f"- Calling function: {fc.name}")
                    tool_msg = call_function(fc, verbose=verbose_flag)  # returns types.Content with function_response part
                    # Convert tool response into a user message using types.Content
                    
                    if not tool_msg or not tool_msg.parts or not getattr(tool_msg.parts[0], "function_response", None):
                        print(f"Error: function {fc.name} did not return a valid response. Stopping call.")
                        break
                    messages.append(types.Content(
                        role="user",
                        parts=[types.Part(function_response=tool_msg.parts[0].function_response)]
                    ))
                continue  # next iteration

            final_text = (
                response.text 
                or (
                    response.candidates
                    and response.candidates[0].content.parts
                    and getattr(response.candidates[0].content.parts[0], "text", None)
                )
                or ""
            )
            print(f"Final response: \n{final_text}")
            break

        except genai_errors.ClientError as e:
            code = getattr(e, "code", None)
            resp = getattr(e, "response_json", None) or {}
            if code == 429:
                if tries >= 5:  # optional cap
                    print("Quota exceeded. Try again later.")
                    return
                delay = _parse_retry_delay(resp.get("error", {}).get("details")) or min(2 ** tries, 30)
                print(f"DEBUG: 429, sleeping {delay}s"); sys.stdout.flush()
                time.sleep(delay)
                tries += 1
                continue
            else:
                msg = resp.get("error", {}).get("message", str(e))
                print(f"API error: {msg}")
                return

if __name__ == "__main__":
    prompt_args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    user_prompt = " ".join(prompt_args)

    if len(user_prompt) < 1:
        print("No conversation prompt was provided")
        exit(1)
    
    verbose_flag = "--verbose" in sys.argv
    
    main(user_prompt, verbose_flag)
