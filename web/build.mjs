import {context} from 'esbuild';import {cpSync,mkdirSync,rmSync} from 'fs';
const out='../studio/static';rmSync(out,{recursive:true,force:true});mkdirSync(out+'/media',{recursive:true});
cpSync('src/index.html',out+'/index.html');cpSync('src/thumbs',out+'/thumbs',{recursive:true});cpSync('node_modules/blockly/media',out+'/media',{recursive:true});
const c=await context({entryPoints:['src/main.js','src/style.css'],bundle:true,format:'esm',splitting:true,minify:!process.argv.includes('--watch'),outdir:out,loader:{'.woff2':'file','.ttf':'file','.json':'json'},logLevel:'info',target:'es2022'});
if(process.argv.includes('--watch'))await c.watch();else{await c.rebuild();await c.dispose()}
