/* Blue Jovian · reusable, dependency-free planet renderer. */
const PlanetRender = (() => {
  function makePalette(hex) {
    const base = [1, 3, 5].map(start => parseInt(hex.slice(start, start + 2), 16) / 255);
    return [-.72, -.40, 0, .50, .87].map(tone => base.map(channel =>
      tone < 0 ? channel * (1 + tone) : channel + (1 - channel) * tone
    ));
  }

  const vertex = `#version 300 es
  void main(){
    vec2 pos = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(pos * 2.0 - 1.0, 0, 1);
  }`;
  const fragment = `#version 300 es
  precision highp float;
  uniform sampler2D atmosphere;
  uniform vec2 resolution;
  uniform float clock, flow, shadowStrength;
  uniform vec3 stops[5];
  out vec4 pixel;
  void main(){
    vec2 p = (2.0 * gl_FragCoord.xy - resolution) / min(resolution.x, resolution.y) / .978;
    float r = length(p);
    float edge = 2.1 / min(resolution.x,resolution.y);
    if (r > 1.0+edge) {pixel=vec4(0); return;}
    vec3 n = vec3(p,sqrt(max(0.0,1.0-dot(p,p))));
    vec2 q = mat2(.985,-.173,.173,.985)*n.xy;
    float lon = atan(q.x,n.z);
    float u=.5+lon/6.2831853;
    float v=.5-asin(clamp(q.y,-1.,1.))/3.14159265;
    float phase=lon+clock*.033;
    float drift=clock*.0024+.022*sin(clock*.17+v*30.)+.009*sin(clock*.25-v*66.);
    float bend=sin(phase*5.+v*31.)*cos(v*49.-clock*.20)
              +.41*sin(phase*12.-clock*.13+v*110.);
    vec2 uv=vec2(u+drift+flow*.007*bend, v+flow*.0038*bend);
    float cloudy=texture(atmosphere,uv).r;
    float k=clamp(cloudy*4.,0.,3.999);
    int index=int(k);
    vec3 albedo=mix(stops[index],stops[index+1],fract(k));
    float alpha=1.-smoothstep(1.-edge,1.+edge,r);
    float shade=1.-shadowStrength*smoothstep(0.,1.,.50+.44*n.x-.38*n.y-.45*n.z);
    pixel=vec4(albedo*shade*alpha,alpha);
  }`;

  function gpuRenderer(canvas, map) {
    const gl = canvas.getContext('webgl2',{alpha:true,antialias:false,preserveDrawingBuffer:true,powerPreference:'low-power'});
    if (!gl) return null;
    const program=gl.createProgram();
    for(const [type,source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
      const shader=gl.createShader(type);
      gl.shaderSource(shader,source);
      gl.compileShader(shader);
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program,shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(program);
    if(!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const tex=gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D,tex);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB,gl.RGB,gl.UNSIGNED_BYTE,map);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
    gl.generateMipmap(gl.TEXTURE_2D);
    const uniform = name => gl.getUniformLocation(program,name);
    const time=uniform('clock'), flow=uniform('flow'), size=uniform('resolution'), stops=uniform('stops[0]');
    const shadow=uniform('shadowStrength');
    return (t,f,colors,strength=.12) => {
      gl.viewport(0,0,canvas.width,canvas.height);
      gl.uniform2f(size,canvas.width,canvas.height);
      gl.uniform1f(time,t);
      gl.uniform1f(flow,f);
      gl.uniform1f(shadow,strength);
      gl.uniform3fv(stops,colors.flat());
      gl.drawArrays(gl.TRIANGLES,0,3);
    };
  }

  function cpuRenderer(canvas,map){
    const buffer=document.createElement('canvas');
    buffer.width=map.width; buffer.height=map.height;
    const ctx=buffer.getContext('2d',{willReadFrequently:true});
    ctx.drawImage(map,0,0);
    const tex=ctx.getImageData(0,0,map.width,map.height).data;
    const output=canvas.getContext('2d');
    let size=0,surface,points=[];
    return (t,flow,colors,strength=.12) => {
      if(canvas.width!==size){
        size=canvas.width; surface=output.createImageData(size,size); points=[];
        for(let y=0;y<size;y++) for(let x=0;x<size;x++){
          const a=((x+.5)*2/size-1)/.978,b=(1-(y+.5)*2/size)/.978,r=Math.hypot(a,b);
          if(r>=1) continue;
          const z=Math.sqrt(1-r*r),lon=Math.atan2(.985*a+.173*b,z);
          const v=.5-Math.asin(Math.max(-1,Math.min(1,-.173*a+.985*b)))/Math.PI;
          const t=Math.max(0,Math.min(1,.50+.44*a-.38*b-.45*z));
          const shadowWeight=t*t*(3-2*t);
          points.push([4*(y*size+x),lon,v,shadowWeight]);
          surface.data[4*(y*size+x)+3]=255*Math.min(1,(1-r)*size/2);
        }
      }
      for(const [i,lon,v,shadowWeight] of points){
        const shade=1-strength*shadowWeight;
        const phase=lon+t*.033;
        const bend=Math.sin(phase*5+v*31)*Math.cos(v*49-t*.2)+.41*Math.sin(phase*12-t*.13+v*110);
        const u=.5+lon/(2*Math.PI)+t*.0024+.022*Math.sin(t*.17+v*30)+.009*Math.sin(t*.25-v*66)+flow*.007*bend;
        const xx=Math.floor((u-Math.floor(u))*map.width);
        const yy=Math.max(0,Math.min(map.height-1,Math.floor((v+flow*.0038*bend)*map.height)));
        const k=Math.min(3.999,tex[(yy*map.width+xx)*4]*4/255),j=Math.floor(k),f=k-j;
        for(let c=0;c<3;c++) surface.data[i+c]=255*shade*(colors[j][c]*(1-f)+colors[j+1][c]*f);
      }
      output.putImageData(surface,0,0);
    };
  }
  async function create(canvas){
    const map=new Image();
    map.src='/jovian-map.jpg';
    await map.decode();
    let draw;
    try{draw=gpuRenderer(canvas,map);}catch(error){console.warn(error);}
    if(draw) return {canvas,draw,hardware:true};
    const copy=canvas.cloneNode(false); canvas.replaceWith(copy);
    return {canvas:copy,draw:cpuRenderer(copy,map),hardware:false};
  }
  return {create,makePalette};
})();
