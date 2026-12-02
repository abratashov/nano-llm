# frozen_string_literal: true

require 'json'
require_relative '../evaluation/benchmark'

root = File.expand_path('../..', __dir__)
abort 'Usage: bin/benchmark MODEL_NAME DATASET_YAML [OUTPUT_JSON]' if ARGV.length < 2 || ARGV.length > 3
model_name, dataset_path, output_path = ARGV
runtime = NanoLLM::ModelRuntime.new(model_name, root: root)
results = NanoLLM::Benchmark.new(runtime: runtime).run(dataset_path: dataset_path)
json = JSON.pretty_generate(results)
if output_path
  File.write(output_path, "#{json}\n")
  puts "Benchmark saved: #{output_path}"
else
  puts json
end
