require_relative "model_runtime"
abort "Usage: ruby lib/chat_cli.rb MODEL_NAME" unless ARGV.length == 1
NanoLLM::ModelRuntime.new(ARGV.first).chat
