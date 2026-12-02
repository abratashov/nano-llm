# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/training/learning_rate_scheduler'

class LearningRateSchedulerTest < Minitest::Test
  def test_constant_schedule
    scheduler = NanoLLM::LearningRateScheduler.new(type: 'constant', initial_rate: 0.1, epochs: 4)
    assert_equal([0.1, 0.1, 0.1], [1, 2, 4].map { |epoch| scheduler.rate_for(epoch) })
  end

  def test_exponential_schedule_decays
    scheduler = NanoLLM::LearningRateScheduler.new(type: 'exponential', initial_rate: 0.1, epochs: 4, decay_rate: 0.5)
    assert_equal 0.1, scheduler.rate_for(1)
    assert_equal 0.05, scheduler.rate_for(2)
  end

  def test_cosine_schedule_reaches_minimum_at_last_epoch
    scheduler = NanoLLM::LearningRateScheduler.new(type: 'cosine', initial_rate: 0.1, epochs: 4, minimum_rate: 0.01)
    assert_in_delta 0.01, scheduler.rate_for(4), 1e-12
  end
end
