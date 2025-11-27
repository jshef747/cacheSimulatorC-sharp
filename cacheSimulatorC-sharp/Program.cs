using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes; // For flexible JSON parsing

namespace CacheSimulator
{
    class Program
    {
        // --- Configuration ---
        private const string ApiUrl = "http://localhost:11434/api";
        private const string JudgeModel = "llama3.2";
        private const string EmbedModel = "all-minilm"; // Using Ollama for embeddings
        private const string PromptsFile = "prompts.jsonl";
        private const double SimilarityThreshold = 0.8;
        private const int DifficultyThreshold = 3;

        // Static HTTP Client (Best practice in C#)
        private static readonly HttpClient HttpClient = new HttpClient();
        
        // JSON Options (Relaxed parsing)
        private static readonly JsonSerializerOptions JsonOptions = new JsonSerializerOptions 
        { 
            PropertyNameCaseInsensitive = true,
            ReadCommentHandling = JsonCommentHandling.Skip,
            AllowTrailingCommas = true
        };

        static async Task Main(string[] args)
        {
            // 1. Setup & Load
            Console.WriteLine("Loading embedding model (simulated via Ollama API)...");
            
            if (!File.Exists(PromptsFile))
            {
                Console.WriteLine($"Error: {PromptsFile} not found. Please create it first.");
                return;
            }

            // Parse lines (Replicating Python's flexible parsing logic)
            var incomingStream = new List<PromptItem>();
            foreach (var line in File.ReadAllLines(PromptsFile))
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                incomingStream.Add(ParseLine(line));
            }

            // The Cache: List of (Text, EmbeddingVector, MetaData)
            var cache = new List<CacheEntry>();

            Console.WriteLine($"\n--- Starting Smart Router Simulation (Count: {incomingStream.Count}) ---");
            Console.WriteLine($"Hit Condition: (Similarity > {SimilarityThreshold}) OR (Difficulty < {DifficultyThreshold})\n");

            // Statistics
            int hits = 0;
            int dbHits = 0;
            int easyHits = 0;
            int misses = 0;

            // 2. Main Loop
            for (int i = 0; i < incomingStream.Count; i++)
            {
                var item = incomingStream[i];
                string promptText = item.Text;
                
                // Truncate for display
                string displayPrompt = promptText.Length > 40 ? promptText.Substring(0, 40) + "..." : promptText;
                Console.WriteLine($"[{i + 1}] Processing: \"{displayPrompt}\"");

                // --- Step A: Get Difficulty ---
                int difficulty;
                
                // Check if 'difficulty' is in the meta overrides (Python logic)
                if (item.Meta.ContainsKey("difficulty") && int.TryParse(item.Meta["difficulty"]?.ToString(), out int metaDiff))
                {
                    difficulty = metaDiff;
                }
                else
                {
                    difficulty = await GetDifficultyScoreAsync(promptText);
                }

                // --- Step B: Generate Embedding ---
                float[] currentEmbedding = await GetEmbeddingAsync(promptText);

                // --- Step C: Check Cache ---
                double maxSimilarity = 0.0;
                string mostSimilarText = "";

                if (cache.Count > 0)
                {
                    foreach (var entry in cache)
                    {
                        double sim = CosineSimilarity(currentEmbedding, entry.Vector);
                        if (sim > maxSimilarity)
                        {
                            maxSimilarity = sim;
                            mostSimilarText = entry.Text;
                        }
                    }
                }

                // --- Step D: Determine Hit or Miss (OR Logic) ---
                bool isSimilar = maxSimilarity > SimilarityThreshold;
                bool isEasy = difficulty < DifficultyThreshold;

                if (isSimilar || isEasy)
                {
                    string hitType = isSimilar ? "CACHE MATCH" : "FAST PATH (EASY)";
                    Console.WriteLine($"    ✅ HIT [{hitType}] (Sim: {maxSimilarity:F2} | Diff: {difficulty})");

                    if (isSimilar)
                    {
                        string matchDisplay = mostSimilarText.Length > 40 ? mostSimilarText.Substring(0, 40) + "..." : mostSimilarText;
                        Console.WriteLine($"       Matched: \"{matchDisplay}\"");
                        dbHits++;
                    }
                    else
                    {
                        easyHits++;
                    }
                    hits++;
                }
                else
                {
                    Console.WriteLine($"    ❌ MISS (New Topic & Hard) (Sim: {maxSimilarity:F2} | Diff: {difficulty})");
                    Console.WriteLine("       -> Added to cache.");
                    misses++;

                    cache.Add(new CacheEntry(promptText, currentEmbedding, item.Meta));
                }
                Console.WriteLine(new string('-', 50));
            }

            // 3. Summary
            Console.WriteLine("\n--- Simulation Summary ---");
            Console.WriteLine($"Total Requests: {incomingStream.Count}");
            Console.WriteLine($"DB Hits: {dbHits}");
            Console.WriteLine($"Easy Hits: {easyHits}");
            Console.WriteLine($"Hits (Fast Path): {hits}");
            Console.WriteLine($"Misses (Slow Path): {misses}");

            if (incomingStream.Count > 0)
            {
                double total = incomingStream.Count;
                Console.WriteLine($"Optimization Rate: {(hits / total) * 100:F1}%");
                Console.WriteLine($"Cache Size at End: {cache.Count} items");
                Console.WriteLine($"Data base hit rate: {(dbHits / total) * 100:F1}%");
                Console.WriteLine($"Easy hit rate: {(easyHits / total) * 100:F1}%");
            }
        }

        // --- Helper Functions ---

        // 1. Parsing Logic (Replicates Python's flexible JSON/Text handling)
        static PromptItem ParseLine(string line)
        {
            try
            {
                var node = JsonNode.Parse(line);
                if (node is JsonObject obj)
                {
                    // Check for 'text' or 'prompt' keys
                    string text = obj["text"]?.ToString() ?? obj["prompt"]?.ToString();
                    
                    if (text == null)
                    {
                        // Fallback: stringify the whole object
                        text = node.ToJsonString();
                    }

                    // Extract meta (everything except text/prompt)
                    var meta = new Dictionary<string, object>();
                    foreach (var kvp in obj)
                    {
                        if (kvp.Key != "text" && kvp.Key != "prompt")
                        {
                            meta[kvp.Key] = kvp.Value?.ToString();
                        }
                    }
                    return new PromptItem(line, text, meta);
                }
                else
                {
                    // It's valid JSON but not an object (e.g. list or number)
                    return new PromptItem(line, node.ToJsonString(), new Dictionary<string, object>());
                }
            }
            catch (JsonException)
            {
                // Plain text line
                return new PromptItem(line, line, new Dictionary<string, object>());
            }
        }

        // 2. Ollama API: Difficulty
        static async Task<int> GetDifficultyScoreAsync(string prompt)
        {
            var systemInstruction = 
                "You are a strict API designed to classify prompt complexity. Analyze the user's prompt and assign a complexity score (1-5).\n" +
                "Rubric:\n- 1 (Trivial): Simple facts.\n- 3 (Moderate): Requires context.\n- 5 (Complex): Deep analysis/Coding.\n" +
                "Output JSON ONLY: {\"score\": <int>}";

            var payload = new
            {
                model = JudgeModel,
                prompt = $"{systemInstruction}\n\nPROMPT: {prompt}",
                format = "json",
                stream = false,
                temperature = 0.0
            };

            try
            {
                var content = new StringContent(JsonSerializer.Serialize(payload), Encoding.UTF8, "application/json");
                var response = await HttpClient.PostAsync($"{ApiUrl}/generate", content);
                response.EnsureSuccessStatusCode();

                var jsonResponse = await response.Content.ReadAsStringAsync();
                var doc = JsonDocument.Parse(jsonResponse);
                
                // Ollama returns a JSON string inside the 'response' field
                if (doc.RootElement.TryGetProperty("response", out var innerJsonElement))
                {
                    var innerJson = innerJsonElement.GetString();
                    var innerDoc = JsonDocument.Parse(innerJson);
                    if (innerDoc.RootElement.TryGetProperty("score", out var scoreEl))
                    {
                        return scoreEl.GetInt32();
                    }
                }
                return 3;
            }
            catch
            {
                return 3; // Default fallback
            }
        }

        // 3. Ollama API: Embeddings
        static async Task<float[]> GetEmbeddingAsync(string prompt)
        {
            var payload = new { model = EmbedModel, prompt = prompt };

            try
            {
                var content = new StringContent(JsonSerializer.Serialize(payload), Encoding.UTF8, "application/json");
                var response = await HttpClient.PostAsync($"{ApiUrl}/embeddings", content);
                response.EnsureSuccessStatusCode();

                var jsonResponse = await response.Content.ReadAsStringAsync();
                var doc = JsonDocument.Parse(jsonResponse);
                
                if (doc.RootElement.TryGetProperty("embedding", out var embeddingEl))
                {
                    // Convert JSON array to float array
                    return JsonSerializer.Deserialize<float[]>(embeddingEl.GetRawText());
                }
                return Array.Empty<float>();
            }
            catch
            {
                return Array.Empty<float>();
            }
        }

        // 4. Math: Cosine Similarity
        static double CosineSimilarity(float[] vectorA, float[] vectorB)
        {
            if (vectorA.Length != vectorB.Length || vectorA.Length == 0) return 0.0;

            double dotProduct = 0.0;
            double normA = 0.0;
            double normB = 0.0;

            for (int i = 0; i < vectorA.Length; i++)
            {
                dotProduct += vectorA[i] * vectorB[i];
                normA += vectorA[i] * vectorA[i];
                normB += vectorB[i] * vectorB[i];
            }

            if (normA == 0 || normB == 0) return 0.0;

            return dotProduct / (Math.Sqrt(normA) * Math.Sqrt(normB));
        }
    }

    // --- Data Classes ---

    // Holds the parsed input
    record PromptItem(string Raw, string Text, Dictionary<string, object> Meta);

    // Holds the cached data
    record CacheEntry(string Text, float[] Vector, Dictionary<string, object> Meta);
}