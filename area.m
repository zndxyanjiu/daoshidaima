function [S,r1] = area(x1,y1,x2,y2,theta,R1,R2)
%两风机叶轮面积相同,不在同一位置,同一水平线上无重叠
%2号风机为基准，theta为角度
alpha=(270-theta)*pi/180;
beita=atan((x2-x1)/(y1-y2));
L=sqrt((x1-x2)^2+(y1-y2)^2);
d=L*abs(sin(alpha+beita));
k=0.04;
r1=R1+k*L*abs(cos(alpha+beita));
if x2==x1&&y2>y1
    gama=pi/2;
elseif x2==x1&&y2<y1
    gama=3*pi/2;
elseif x2<x1&&y2==y1
    gama=pi;
elseif x2>x1&&y2==y1
    gama=0;
elseif x2>x1&&y2>y1
    gama=atan((y2-y1)/(x2-x1));
elseif x2>x1&&y2<y1
    gama=atan((y2-y1)/(x2-x1))+2*pi;
elseif x2<x1&&y2>y1
    gama=atan((y2-y1)/(x2-x1))+pi;
elseif x2<x1&&y2<y1
    gama=atan((y2-y1)/(x2-x1))+pi;
end
q=abs(gama-theta*pi/180);
if d>=r1+R2||q>=(pi/2)
    S=0;
elseif d<=r1-R2
    S=pi*(R2)^2;
else
u=2*acos((R2^2+d^2-r1^2)/(2*R2*d));
v=2*acos((r1^2+d^2-R2^2)/(2*r1*d));
h=2*R2*abs(sin(u/2));
S1=v*(r1^2)/2;
S2=u*(R2^2)/2;
S=S1+S2-h*d/2;
end




