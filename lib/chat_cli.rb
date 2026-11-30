require "optparse"
require_relative "model_runtime"

options = { retrieval: false }
parser = OptionParser.new do |opts|
  opts.banner = "Usage: bin/chat [--no-llm] MODEL_NAME"
  opts.on("--no-llm", "Answer from matching training examples without generation") do
    options[:retrieval] = true
  end
end

begin
  parser.parse!(ARGV)
rescue OptionParser::ParseError => error
  abort "#{error.message}\n#{parser}"
end

abort parser.to_s unless ARGV.length == 1

NanoLLM::ModelRuntime.new(ARGV.first).chat(retrieval: options[:retrieval])
