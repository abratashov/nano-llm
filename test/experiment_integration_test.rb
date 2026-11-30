require "minitest/autorun"
require_relative "../lib/experiment"

class ExperimentIntegrationTest < Minitest::Test
  def test_training_reduces_training_loss_and_reports_held_out_metrics
    root = File.expand_path("..", __dir__)
    data = File.join(root, "artefacts/nano-llm-m1-text-en/data")
    experiment = NanoLLM::Experiment.new(epochs: 20, seed: 42)
    results = experiment.run(
      train_path: File.join(data, "train.yml"),
      validation_path: File.join(data, "validation.yml"),
      test_path: File.join(data, "test.yml")
    )

    assert_operator results[:train_after][:loss], :<, results[:train_before][:loss]
    assert_equal 20, results[:training_examples]
    assert_operator results[:parameter_count], :>, 0
    assert_equal results[:parameter_count], results[:architecture][:parameter_count]
    assert_equal 1, results[:architecture][:num_layers]
    assert_equal 3, results[:validation_examples]
    assert_equal 3, results[:test_examples]
    assert results[:validation_after][:perplexity].finite?
    assert results[:test_after][:loss].finite?
    assert_kind_of String, results[:generated_text]
    assert_equal 20, results[:epochs]
    assert_operator results[:performance][:data_preparation_seconds], :>=, 0
    assert_operator results[:performance][:training][:model_forward_seconds], :>=, 0
    assert_operator results[:performance][:training][:backward_pass_seconds], :>=, 0
    assert_operator results[:performance][:training][:optimizer_step_seconds], :>=, 0
  end
end
