# frozen_string_literal: true

# This is a Ruby implementation of the neural network from:
# https://www.freecodecamp.org/news/neural-networks-explained-simply-in-python

require_relative 'feed_forward_network'

module XorExample
  class Example
    TRAINING_DATA = {
      [0.0, 0.0] => [0.0],
      [0.0, 1.0] => [1.0],
      [1.0, 0.0] => [1.0],
      [1.0, 1.0] => [0.0]
    }.freeze
    TRAINING_INPUTS = TRAINING_DATA.keys
    TRAINING_TARGETS = TRAINING_DATA.values

    EXPECTED_CLASSES = [0, 1, 1, 0].freeze

    def self.run
      network = build_network
      network.train(
        TRAINING_INPUTS,
        TRAINING_TARGETS,
        epochs: 10_000,
        learning_rate: 0.1,
        debug: true,
        show_epochs_amount: 5
      )
      evaluate(network)
    end

    private

    def self.evaluate(network)
      predictions = network.predict(TRAINING_INPUTS)
      print_predictions(predictions)
      verify_predictions!(predictions)

      puts 'All XOR tests passed!'
    end

    def self.build_network
      NeuralNet::Network.new(
        layer_sizes: [2, 4, 1],
        activations: %i[tanh sigmoid],
        loss: :binary_cross_entropy,
        rng: Random.new(42)
      )
    end

    def self.print_predictions(predictions)
      puts "\nPredictions:"
      predictions.to_a.each do |row|
        puts format('%<prediction>.4f', prediction: row[0])
      end
    end

    def self.verify_predictions!(predictions)
      predictions.to_a.each_with_index do |row, index|
        predicted_class = row[0].round
        next if predicted_class == EXPECTED_CLASSES[index]

        raise "Test failed for #{TRAINING_INPUTS[index]}: " \
              "expected #{EXPECTED_CLASSES[index]}, got #{predicted_class}"
      end
    end
  end
end

XorExample::Example.run if $PROGRAM_NAME == __FILE__
