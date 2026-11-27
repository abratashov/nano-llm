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
puts "Final gradient norm: #{format('%.6f', experiment.training_history.last[:gradient_norm])}"
puts "Final validation loss: #{format('%.4f', experiment.training_history.last[:validation_loss])}"
puts "Generated: #{results[:generated_text]}"
