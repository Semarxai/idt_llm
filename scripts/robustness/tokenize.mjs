import t from 'llama-tokenizer-js'; import fs from 'fs';
const x=JSON.parse(fs.readFileSync(process.argv[2]));
fs.writeFileSync(process.argv[3],JSON.stringify(x.map(s=>s?t.encode(s,false,true):[])));
