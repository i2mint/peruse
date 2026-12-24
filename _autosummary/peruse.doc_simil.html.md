# peruse.doc_simil

Similarity between waveforms seen as documents of snips (tf-idf vectors and their distances).

### Classes

| [`DocSimilScorer`](#peruse.doc_simil.DocSimilScorer)([vectorizer])              |    |
|--------------------------------------------------------------------------------------------|----|
| [`SnipDocSimilScorer`](#peruse.doc_simil.SnipDocSimilScorer)([vectorizer, snipper]) |    |
| [`SnipSeqStore`](#peruse.doc_simil.SnipSeqStore)(snips[, doc_size])           |    |
| `Utils`()                                                                                  |    |

### *class* peruse.doc_simil.DocSimilScorer(vectorizer=TfidfVectorizer(preprocessor=<function snips_to_str>, token_pattern=None, tokenizer=<class 'list'>))

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

```pycon
>>> dss = DocSimilScorer()
>>> snips_to_learn_with = [[2, 0, 1, 0], [2, 0, 2, 0]]
>>> _ = dss.fit_vectorizer(snips_to_learn_with)
>>>
>>> vect = dss.docs_to_vect([[2, 0, 1, 0]]).toarray()
>>> assert np.isclose(vect, np.array([[0.75726441, 0.53215436, 0.37863221]])).all()
>>>
>>> simil_scores = dss.simil_scores([[2, 0, 2, 0]],
...                                 [[2, 0, 2, 0], [2, 0, 1, 0], [2, 2, 2, 2]])
>>> assert np.isclose(simil_scores,
...                   np.array([0., 0.1967998, 0.29289322])).all()
```

### *class* peruse.doc_simil.SnipDocSimilScorer(vectorizer=TfidfVectorizer(preprocessor=<function snips_to_str>, token_pattern=None, tokenizer=<class 'list'>), snipper=<slang.snippers.FittableSnipper object>)

Bases: [`DocSimilScorer`](#peruse.doc_simil.DocSimilScorer)

### *class* peruse.doc_simil.SnipSeqStore(snips, doc_size=20)

Bases: `KvReader`
