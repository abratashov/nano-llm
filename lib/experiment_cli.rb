require_relative "experiment"
root = File.expand_path("..", __dir__)
data = File.join(root, "artefacts/nano-llm-m1-text-en/data")
experiment = NanoLLM::Experiment.new
results = experiment.run(train_path: File.join(data, "train.yml"), validation_path: File.join(data, "validation.yml"), test_path: File.join(data, "test.yml"))
puts "Vocabulary: #{results[:vocabulary_size]} tokens"
puts "Training loss: #{format('%.4f', results[:train_before][:loss])} -> #{format('%.4f', results[:train_after][:loss])}"
puts "Training perplexity: #{format('%.2f', results[:train_before][:perplexity])} -> #{format('%.2f', results[:train_after][:perplexity])}"
puts "Validation loss: #{format('%.4f', results[:validation_before][:loss])} -> #{format('%.4f', results[:validation_after][:loss])}"
puts "Test loss: #{format('%.4f', results[:test_after][:loss])}"
if results[:validation_assistant_only_after]
  puts "Validation assistant-only loss/perplexity: #{format('%.4f', results[:validation_assistant_only_after][:loss])}/#{format('%.2f', results[:validation_assistant_only_after][:perplexity])}"
  puts "Validation assistant-only accuracy/targets: #{format('%.4f', results[:validation_assistant_only_after][:token_accuracy])}/#{results[:validation_assistant_only_after][:target_tokens]}"
end
if results[:test_assistant_only_after]
  puts "Test assistant-only loss/perplexity: #{format('%.4f', results[:test_assistant_only_after][:loss])}/#{format('%.2f', results[:test_assistant_only_after][:perplexity])}"
  puts "Test assistant-only accuracy/targets: #{format('%.4f', results[:test_assistant_only_after][:token_accuracy])}/#{results[:test_assistant_only_after][:target_tokens]}"
end
puts "Final gradient norm: #{format('%.6f', experiment.training_history.last[:gradient_norm])}"
puts "Final validation loss: #{format('%.4f', experiment.training_history.last[:validation_loss])}"
puts "Generated: #{results[:generated_text]}"
