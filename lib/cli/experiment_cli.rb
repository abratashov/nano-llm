# frozen_string_literal: true

require_relative '../experiments/experiment'
root = File.expand_path('../..', __dir__)
data = File.join(root, 'artefacts/nano-llm-plato/data')
experiment = NanoLLM::Experiment.new
results = experiment.run(
  train_path: File.join(data, 'train.yml'),
  validation_path: File.join(data, 'validation.yml'),
  test_path: File.join(data, 'test.yml')
)
puts "Vocabulary: #{results[:vocabulary_size]} tokens"
training_loss_before = format('%.4f', results[:train_before][:loss])
training_loss_after = format('%.4f', results[:train_after][:loss])
puts "Training loss: #{training_loss_before} -> #{training_loss_after}"
training_perplexity_before = format('%.2f', results[:train_before][:perplexity])
training_perplexity_after = format('%.2f', results[:train_after][:perplexity])
puts "Training perplexity: #{training_perplexity_before} -> #{training_perplexity_after}"
validation_loss_before = format('%.4f', results[:validation_before][:loss])
validation_loss_after = format('%.4f', results[:validation_after][:loss])
puts "Validation loss: #{validation_loss_before} -> #{validation_loss_after}"
puts "Test loss: #{format('%.4f', results[:test_after][:loss])}"
if results[:validation_assistant_only_after]
  validation_loss = format('%.4f', results[:validation_assistant_only_after][:loss])
  validation_perplexity = format('%.2f', results[:validation_assistant_only_after][:perplexity])
  puts "Validation assistant-only loss/perplexity: #{validation_loss}/#{validation_perplexity}"
  validation_accuracy = format('%.4f', results[:validation_assistant_only_after][:token_accuracy])
  validation_targets = results[:validation_assistant_only_after][:target_tokens]
  puts "Validation assistant-only accuracy/targets: #{validation_accuracy}/#{validation_targets}"
end
if results[:test_assistant_only_after]
  test_loss = format('%.4f', results[:test_assistant_only_after][:loss])
  test_perplexity = format('%.2f', results[:test_assistant_only_after][:perplexity])
  puts "Test assistant-only loss/perplexity: #{test_loss}/#{test_perplexity}"
  test_accuracy = format('%.4f', results[:test_assistant_only_after][:token_accuracy])
  test_targets = results[:test_assistant_only_after][:target_tokens]
  puts "Test assistant-only accuracy/targets: #{test_accuracy}/#{test_targets}"
end
gradient_norm = format('%.6f', experiment.training_history.last[:gradient_norm])
puts "Final gradient norm: #{gradient_norm}"
last_validation_loss = format('%.4f', experiment.training_history.last[:validation_loss])
puts "Final validation loss: #{last_validation_loss}"
puts "Generated: #{results[:generated_text]}"
