# nano-llm-lang

## Content

- [Vocabulary](#vocabulary)
- [Grammar](#grammar)
- [Chat](#chat)

This is a tiny LLM model that covers minimal vocabulary & grammar patterns that describe the nature.

# Vocabulary

```yml
subject:
  ant
  bee
  bird
  cat
  dog
  dolphin
  fish
  horse
  rabbit
  wolf

action:
  chase
  drink
  eat
  find
  follow
  help
  like
  move
  see
  sleep

object:
  bone
  flower
  food
  grass
  insect
  nest
  river
  stone
  tree
  water

functional:
  and
  but
  not
  or
```

# Grammar

SUBJECT [not] ACTION OBJECT [OBJECT...] [or/and/but] [ACTION OBJECT ...]

```sh
# To see examples run:
bin/data_export nano-llm-lang
cat artefacts/nano-llm-lang/export/train.txt | sed 's/^[^|]*| *//; s/ *| */ /g'
# =>
#...
fish move water and sleep water
fish follow insect or insect
rabbit eat grass or sleep
wolf eat food
bird sleep nest grass
#...
```

# Chat

On user input the assistant suggest the most relevant sentence ending

```sh
bin/build nano-llm-lang

bin/chat --res-size 3 --reset nano-llm-lang

You> bird eat
Assistant> insect and insect

You> dog sleep
Assistant> grass and tree

You> wolf move
Assistant> grass and tree

You> bird sleep
Assistant> nest or tree

You> bee find
Assistant> flower and insect
#...
```

See full [README](../README.md).
