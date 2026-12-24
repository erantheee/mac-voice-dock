class Mic extends AudioWorkletProcessor {
 constructor(){
  super();this.buf=new Float32Array(480);this.i=0;this.q=[];this.pos=0;this.ready=false
  this.port.onmessage=e=>{if(e.data===null){this.q=[];this.ready=false;this.pos=0;return}
   this.q.push(e.data);if(this.q.length>=3)this.ready=true
   if(this.q.length>12){this.q=this.q.slice(-3);this.pos=0}}
 }
 process(inputs,outputs){
  const a=inputs[0][0],o=outputs[0][0]
  for(let j=0;j<o.length;j++){
   if(a){this.buf[this.i++]=a[j];if(this.i===480){this.port.postMessage(this.buf);this.i=0}}
   if(this.ready&&this.q.length){o[j]=this.q[0][this.pos++];if(this.pos===480){this.q.shift();this.pos=0;if(!this.q.length)this.ready=false}}
  }return true
 }
}
registerProcessor('dock-mic',Mic)
