# frozen_string_literal: true

require 'json'

module NanoLLM
  # Stores model parameters and optional metadata in a portable JSON checkpoint.
  class Checkpoint
    FORMAT_VERSION = 1

    def self.save(path, model:, metadata: {})
      raise ArgumentError, 'model must respond to parameters' unless model.respond_to?(:parameters)
      raise ArgumentError, 'metadata must be a hash' unless metadata.is_a?(Hash)

      payload = { format_version: FORMAT_VERSION, metadata: metadata, parameters: model.parameters }
      File.write(path, JSON.pretty_generate(payload))
      path
    end

    def self.load(path, model:)
      raise ArgumentError, 'model must respond to load_parameters!' unless model.respond_to?(:load_parameters!)

      payload = JSON.parse(File.read(path), symbolize_names: true)
      unless payload.is_a?(Hash) && payload[:format_version] == FORMAT_VERSION && payload[:parameters].is_a?(Hash)
        raise ArgumentError,
              'unsupported or invalid checkpoint format'
      end

      model.load_parameters!(payload[:parameters])
      payload[:metadata] || {}
    rescue JSON::ParserError => e
      raise ArgumentError, "invalid checkpoint JSON: #{e.message}"
    end
  end
end
