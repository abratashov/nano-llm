# frozen_string_literal: true

require 'optparse'
require_relative '../runtime/model_runtime'

options = { retrieval: false, response_size: nil, reset_each_message: false }
parser = OptionParser.new do |opts|
  opts.banner = 'Usage: bin/chat [--no-llm] [--reset] [--res-size WORDS] MODEL_NAME'
  opts.on('--no-llm', 'Answer from matching training examples without generation') do
    options[:retrieval] = true
  end
  opts.on('--reset', 'Start each message with a fresh context') do
    options[:reset_each_message] = true
  end
  opts.on('--res-size WORDS', Integer, 'Generate a response of exactly this many words') do |length|
    options[:response_size] = length
  end
end

begin
  parser.parse!(ARGV)
rescue OptionParser::ParseError => e
  abort "#{e.message}\n#{parser}"
end

abort parser.to_s unless ARGV.length == 1
abort '--res-size must be a positive integer' if options[:response_size] && !options[:response_size].positive?

NanoLLM::ModelRuntime.new(ARGV.first).chat(
  retrieval: options[:retrieval],
  response_size: options[:response_size],
  reset_each_message: options[:reset_each_message]
)
