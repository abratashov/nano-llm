# frozen_string_literal: true

require 'minitest/autorun'
require 'tmpdir'
require 'yaml'
require_relative '../../lib/experiments/experiment'

class ExperimentIntegrationTest < Minitest::Test
  def test_training_reduces_training_loss_and_reports_held_out_metrics
    Dir.mktmpdir('nano-llm-experiment-') do |data|
      results = run_experiment(data)
      assert_training_results(results)
      assert_evaluation_results(results)
      assert_generation_results(results)
      assert_performance_results(results)
    end
  end

  def run_experiment(data)
    paths = prepare_paths(data).transform_keys { |key| :"#{key}_path" }
    NanoLLM::Experiment.new(epochs: 20, seed: 42).run(**paths)
  end

  def prepare_paths(data)
    { train: 20, validation: 3, test: 3 }.to_h do |split, count|
      source = File.expand_path("../../artefacts/nano-llm-plato/data/#{split}.yml", __dir__)
      path = File.join(data, "#{split}.yml")
      File.write(path, YAML.dump(YAML.safe_load_file(source).first(count)))
      [split, path]
    end
  end

  def assert_training_results(results)
    assert_operator results[:train_after][:loss], :<, results[:train_before][:loss]
    assert_equal 20, results[:training_examples]
    assert_architecture_results(results)
  end

  def assert_architecture_results(results)
    assert_operator results[:parameter_count], :>, 0
    assert_equal results[:parameter_count], results[:architecture][:parameter_count]
    assert_equal 1, results[:architecture][:num_layers]
    assert_equal 20, results[:epochs]
  end

  def assert_evaluation_results(results)
    assert_equal 3, results[:validation_examples]
    assert_equal 3, results[:test_examples]
    assert_unknown_rates(results[:tokenizer_unknown_rates])
    assert results[:validation_after][:perplexity].finite?
    assert results[:test_after][:loss].finite?
  end

  def assert_unknown_rates(rates)
    assert_equal %i[train validation test], rates.keys
    rates.each_value { |rate| assert rate.between?(0.0, 1.0) }
  end

  def assert_assistant_metrics(results)
    assert_equal 'assistant_only', results[:validation_assistant_only_after][:metric_scope]
    assert_operator results[:validation_assistant_only_after][:target_tokens], :>, 0
    assert_operator results[:test_assistant_only_after][:target_tokens], :>, 0
    assert_equal 'assistant_only', results[:train_assistant_only_before][:metric_scope]
  end

  def assert_generation_results(results)
    assert_assistant_metrics(results)
    assert_kind_of String, results[:generated_text]
    assert_generation_baseline(results[:generation_baseline])
  end

  def assert_generation_baseline(baseline)
    assert_equal 42, baseline[:seed]
    categories = baseline[:prompts].map { |sample| sample[:category] }
    assert_equal %w[greeting plato multi_turn uncertain out_of_scope], categories
    assert(baseline[:prompts].all? { |sample| sample.key?(:response) && sample.key?(:empty) })
  end

  def assert_performance_results(results)
    assert_operator results[:performance][:data_preparation_seconds], :>=, 0
    assert_training_timings(results[:performance][:training])
  end

  def assert_training_timings(timings)
    %i[model_forward_seconds backward_pass_seconds optimizer_step_seconds].each do |name|
      assert_operator timings[name], :>=, 0
    end
  end
end
