# peruse.doc_simil

Similarity between waveforms seen as documents of snips (tf-idf vectors and their distances).

### Classes

| [`DocSimilScorer`](#peruse.doc_simil.DocSimilScorer)([vectorizer])    |                                                                                        |
|----------------------------------------------------------------------------------|----------------------------------------------------------------------------------------|
| `SnipDocSimilScorer`([vectorizer, snipper])                                      |                                                                                        |
| [`SnipSeqStore`](#peruse.doc_simil.SnipSeqStore)(snips[, doc_size]) | The documents (windows of `doc_size` snips) of a snips sequence, by their start index. |
| `Utils`()                                                                        |                                                                                        |

### *class* peruse.doc_simil.DocSimilScorer(vectorizer=<factory>)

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

### *class* peruse.doc_simil.SnipSeqStore(snips, doc_size=20)

Bases: `KvReader`

The documents (windows of `doc_size` snips) of a snips sequence, by their start index.

```pycon
>>> s = SnipSeqStore([0, 1, 2, 1], doc_size=3)
>>> list(s), len(s)
([0, 1], 2)
```
