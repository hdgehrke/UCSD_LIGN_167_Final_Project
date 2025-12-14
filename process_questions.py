import os
from google import genai
from google.genai import types

# Optional imports for Anthropic and OpenAI
try:
    import anthropic
except ImportError:
    anthropic = None
    print("Warning: anthropic package not installed. Install with: pip install anthropic")

try:
    import openai
except ImportError:
    openai = None
    print("Warning: openai package not installed. Install with: pip install openai")


# ============================================================================
# MODEL CONFIGURATION
# ============================================================================
# Configure which models to use for each provider.
# Set to None to use all available models, or specify a list of model names.

# All available models for each provider
ALL_GEMINI_MODELS = [
    'gemini-2.5-flash'
]

ALL_ANTHROPIC_MODELS = [
    'claude-3-5-haiku-20241022',
    'claude-sonnet-4-5-20250929',
    'claude-haiku-4-5-20251001',
    'claude-opus-4-5-20251101'
]

ALL_OPENAI_MODELS = [
    'gpt-4o',
    'gpt-4o-mini',
    'gpt-4-turbo',
    'gpt-3.5-turbo',
    'o3',
    'o3-mini'
]

# Model selection: Set to None to use ALL models, or specify a list to use only those
GEMINI_MODELS = None  # None = use all models, or specify list like ['gemini-2.5-flash']
ANTHROPIC_MODELS = None  # None = use all models, or specify list like ['claude-3-5-sonnet-20241022']
OPENAI_MODELS = None  # None = use all models, or specify list like ['gpt-4o-mini']


def ask_gemini(client, question_text, model='gemini-2.5-flash'):
    """Sends a text question to the Gemini model and returns the response."""
    print(f"\n--- Asking Gemini ({model}): '{question_text[:50]}...' ---")
    try:
        response = client.models.generate_content(
            model=model,
            contents=question_text,
        )
        return response.text.strip()
    except Exception as e:
        return f"Error occurred: {e}"


def ask_anthropic(client, question_text, model="claude-3-5-sonnet-20241022"):
    """Sends a text question to the Anthropic Claude model and returns the response."""
    print(f"\n--- Asking Anthropic Claude ({model}): '{question_text[:50]}...' ---")
    try:
        message = client.messages.create(
            model=model,
            max_tokens=1024,
            messages=[
                {"role": "user", "content": question_text}
            ]
        )
        return message.content[0].text.strip()
    except Exception as e:
        return f"Error occurred: {e}"


def ask_openai(client, question_text, model="gpt-4o-mini"):
    """Sends a text question to the OpenAI model and returns the response."""
    print(f"\n--- Asking OpenAI ({model}): '{question_text[:50]}...' ---")
    try:
        # o3 and o3-mini models use max_completion_tokens instead of max_tokens
        if model in ['o3', 'o3-mini']:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": question_text}
                ],
                max_completion_tokens=1024
            )
        else:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": question_text}
                ],
                max_tokens=1024
            )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error occurred: {e}"


def save_results_to_file(results, output_file='results.txt'):
    """Saves the results dictionary to a text file in a readable format."""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("QUESTION PROCESSING RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        for i, (question, question_results) in enumerate(results.items(), 1):
            f.write(f"\n{'='*80}\n")
            f.write(f"QUESTION {i}: {question}\n")
            f.write(f"{'='*80}\n\n")
            
            if not question_results:
                f.write("No answers received.\n\n")
            else:
                for model_key, answer in question_results.items():
                    f.write(f"--- {model_key.upper().replace('_', ' ')} ---\n")
                    f.write(f"{answer}\n\n")
            
            f.write("-" * 80 + "\n\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("END OF RESULTS\n")
        f.write("=" * 80 + "\n")
    
    print(f"\n✓ Results saved to: {output_file}")


def process_text_questions(file_path, providers=None, model_config=None, output_file='results.txt'):
    """Reads questions from a text file and gets answers from specified providers and models.
    
    Args:
        file_path: Path to the text file containing questions
        providers: Dictionary with provider names as keys and their clients as values.
                   Example: {'gemini': gemini_client, 'anthropic': anthropic_client, 'openai': openai_client}
        model_config: Dictionary with provider names as keys and lists of model names as values.
                      Example: {'gemini': ['gemini-2.5-flash'], 'anthropic': ['claude-3-5-sonnet-20241022']}
        output_file: Path to save the results file (default: 'results.txt')
    """
    if not os.path.exists(file_path):
        print(f"Error: The file '{file_path}' was not found.")
        return

    with open(file_path, 'r') as f:
        questions = [line.strip() for line in f if line.strip()]

    print(f"Found {len(questions)} text questions.")
    
    if not providers:
        print("No providers available. Please set up at least one API key.")
        return

    if not model_config:
        model_config = {}

    results = {}
    for question in questions:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print(f"{'='*60}")
        
        question_results = {}
        
        # Ask each available provider with selected models
        if 'gemini' in providers:
            gemini_models = model_config.get('gemini', [])
            if gemini_models:
                for model in gemini_models:
                    answer = ask_gemini(providers['gemini'], question, model)
                    model_key = f"gemini_{model}"
                    question_results[model_key] = answer
                    print(f"Gemini ({model}) Answer: {answer}\n")
        
        if 'anthropic' in providers:
            anthropic_models = model_config.get('anthropic', [])
            if anthropic_models:
                for model in anthropic_models:
                    answer = ask_anthropic(providers['anthropic'], question, model)
                    model_key = f"anthropic_{model}"
                    question_results[model_key] = answer
                    print(f"Anthropic ({model}) Answer: {answer}\n")
        
        if 'openai' in providers:
            openai_models = model_config.get('openai', [])
            if openai_models:
                for model in openai_models:
                    answer = ask_openai(providers['openai'], question, model)
                    model_key = f"openai_{model}"
                    question_results[model_key] = answer
                    print(f"OpenAI ({model}) Answer: {answer}\n")
        
        results[question] = question_results
        print("-" * 60)

    # Save results to file
    save_results_to_file(results, output_file)
    
    return results


def main():
    """Main function to run the script."""
    providers = {}
    model_config = {}
    
    # Initialize Gemini client
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    if gemini_api_key:
        try:
            gemini_client = genai.Client(api_key=gemini_api_key)
            providers['gemini'] = gemini_client
            print("✓ Gemini client initialized")
            # Use all models if GEMINI_MODELS is None, otherwise use specified models
            models_to_use = ALL_GEMINI_MODELS if GEMINI_MODELS is None else GEMINI_MODELS
            model_config['gemini'] = models_to_use
            print(f"  → Using {len(models_to_use)} model(s): {', '.join(models_to_use)}")
        except Exception as e:
            print(f"✗ Failed to initialize Gemini client: {e}")
    else:
        print("⚠ GEMINI_API_KEY not set, skipping Gemini")
    
    # Initialize Anthropic client
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_api_key:
        if anthropic is None:
            print("⚠ Anthropic package not installed. Install with: pip install anthropic")
        else:
            try:
                anthropic_client = anthropic.Anthropic(api_key=anthropic_api_key)
                providers['anthropic'] = anthropic_client
                print("✓ Anthropic client initialized")
                # Use all models if ANTHROPIC_MODELS is None, otherwise use specified models
                models_to_use = ALL_ANTHROPIC_MODELS if ANTHROPIC_MODELS is None else ANTHROPIC_MODELS
                model_config['anthropic'] = models_to_use
                print(f"  → Using {len(models_to_use)} model(s): {', '.join(models_to_use)}")
            except Exception as e:
                print(f"✗ Failed to initialize Anthropic client: {e}")
    else:
        print("⚠ ANTHROPIC_API_KEY not set, skipping Anthropic")
    
    # Initialize OpenAI client
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if openai_api_key:
        if openai is None:
            print("⚠ OpenAI package not installed. Install with: pip install openai")
        else:
            try:
                openai_client = openai.OpenAI(api_key=openai_api_key)
                providers['openai'] = openai_client
                print("✓ OpenAI client initialized")
                # Use all models if OPENAI_MODELS is None, otherwise use specified models
                models_to_use = ALL_OPENAI_MODELS if OPENAI_MODELS is None else OPENAI_MODELS
                model_config['openai'] = models_to_use
                print(f"  → Using {len(models_to_use)} model(s): {', '.join(models_to_use)}")
            except Exception as e:
                print(f"✗ Failed to initialize OpenAI client: {e}")
    else:
        print("⚠ OPENAI_API_KEY not set, skipping OpenAI")
    
    if not providers:
        print("\nError: No API keys found. Please set at least one of:")
        print("  - GEMINI_API_KEY")
        print("  - ANTHROPIC_API_KEY")
        print("  - OPENAI_API_KEY")
        return
    
    # --- Process Text Questions ---
    print(f"\n{'='*60}")
    print("Starting text question processing...")
    print(f"Using providers: {', '.join(providers.keys())}")
    
    # Count total models
    total_models = sum(len(models) for models in model_config.values())
    print(f"Total models selected: {total_models}")
    for provider, models in model_config.items():
        print(f"  {provider}: {len(models)} model(s)")
    print(f"{'='*60}\n")
    
    # Process questions and save to results file
    output_file = 'results.txt'
    process_text_questions('questions.txt', providers, model_config, output_file)

if __name__ == "__main__":
    main()
