"""Predict an intent with the model chosen using validation scores."""
import argparse
import json
from pathlib import Path
import joblib
import torch
from transformers import AutoConfig, AutoTokenizer
from modules.finetune import IntentTransformer, predict
from modules.data import clean_text

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('text')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    root=args.root
    labels=json.loads((root/'features/labels.json').read_text())
    selection=json.loads((root/'reports/results/deployment_selection.json').read_text())
    name=selection['family']
    text=clean_text(args.text)
    if not text:
        parser.error('Text must contain a non-whitespace character')
    if name=='finetuned_bge':
        directory=root/Path(json.loads((root/'reports/results/neural_selection.json').read_text())['directory'])
        info=json.loads((directory/'selection.json').read_text())
        settings=info['settings']
        tok=AutoTokenizer.from_pretrained(directory/'tokenizer')
        model=IntentTransformer(settings['model_id'],len(labels),AutoConfig.from_pretrained(directory/'encoder_config'),
                                normalize_cls=settings.get('normalize_cls',False))
        model.load_state_dict(torch.load(directory/'best.pt',map_location='cpu',weights_only=True))
        encoded=tok([text],max_length=settings['max_len'],truncation=True,padding='max_length',return_tensors='pt')
        prob=predict(model,encoded,torch.device('cpu'))[0]
        print(json.dumps([dict(intent=labels[i],probability=float(prob[i])) for i in prob.argsort()[-3:][::-1]],indent=2))
    elif name.startswith('bge_'):
        from modules.features import encode_bge
        x=encode_bge({s:[text] for s in ('fit','val','test')},64)['test']
        model=joblib.load(root/'models'/f'{name}.joblib')
        print(labels[int(model.predict(x)[0])])
    else:
        obj=joblib.load(root/'models'/f'{name}.joblib')
        print(labels[int(obj['model'].predict(obj['vectorizer'].transform([text]))[0])])

if __name__=='__main__':
    main()
