function [UU,VV,ORD,rr,i] = start1()
%UU,vv为变电站坐标
%不分簇
FJ=27;
x=zeros(FJ+1,1);
y=zeros(FJ+1,1);
x(2:FJ+1)=xlsread('桂山数据.xlsx','A2:A28');
y(2:FJ+1)=xlsread('桂山数据.xlsx','B2:B28');
x(1)=6000*rand;y(1)=6000*rand;   %变电站位置mean(y(2:FJ+1))
UU=x(1);VV=y(1);
u = [1 0 0];
v=zeros(FJ,3);
for i=2:1:FJ+1
    v(i,:)=[x(i)-x(1),y(i)-y(1),0];
end
ThetaInDegrees=zeros(1,FJ);
for i=1:1:FJ
    ThetaInDegrees(i) = atan2d(norm(cross(u,v(i+1,:))),dot(u,v(i+1,:)));
    if v(i+1,2)<0
        ThetaInDegrees(i)=360-ThetaInDegrees(i);
    end
end
[Theta,od]=sort(ThetaInDegrees);
for i=1:7:length(Theta)-6
  op=fix(i/7)+1;
  The(op,1)=i;
  if Theta(i+6)-Theta(i)>=180
    The(op,2)=find(Theta>=(Theta(i+6)-Theta(i))/2+Theta(i),1,'first')-1;
    The(op,3)=The(op,2)+1;
    The(op,4)=i+6;
  else
    The(op,2)=i+6;
     if length(The(op,:))==4
        The(op,3)=0;
        The(op,4)=0;
    end
  end
end
i=22;
op=fix(i/7)+1;
The(op,1)=i;
if Theta(i+5)-Theta(i)>=180
    The(op,2)=find(Theta>=(Theta(i+5)-Theta(i))/2+Theta(i),1,'first')-1;
    The(op,3)=The(op,2)+1;
    The(op,4)=i+5;
else
    The(op,2)=i+5;
    if length(The(op,:))==4
        The(op,3)=0;
    The(op,4)=0;
    end
end
lens=numel(The);
The=reshape(The',1,lens);
The(find(The==0))=[];
the=length(The);
od=od+1;
rr=zeros(2,FJ);
%for k=1:2:the-1
    a1=zeros(FJ+1,FJ+1);
    for i=1:FJ
        a1(1,od(i))=sqrt((x(od(i))-x(1))^2+(y(od(i))-y(1))^2);
        for j=1:FJ
            a1(od(i),od(j))=sqrt((x(od(i))-x(od(j)))^2+(y(od(i))-y(od(j)))^2);
        end
    end
    A2=zeros(FJ+1,FJ+1);
    A2(1,:)=a1(1,:);
    d=1;
    for i=1:FJ
        u=reshape(A2,1,(FJ+1)^2);
        u1=sort(u);
        value=u1(find(u1>0,1,'first'));
        [sx1,sx2]=find(a1==value,1,'first');
        rr(1,i)=sx1;
        rr(2,i)=sx2;
        d=[d;sx2];
        a1(:,sx2)=0;
        a1(sx2,sx1)=0;
        A2=zeros(FJ+1,FJ+1);
        A2(d,:)=a1(d,:);
    end
%end
a=zeros(FJ+1,FJ+1);
for i=1:FJ+1
    for j=1:FJ+1
        a(i,j)=sqrt((x(i)-x(j))^2+(y(i)-y(j))^2);
    end
end
A2=zeros(FJ+1,FJ+1);
A2(1,:)=a(1,:);
b=linspace(2,FJ+1,FJ);
ORD=zeros(1,FJ);
for i=1:FJ
    u=reshape(A2,1,(FJ+1)^2);
    u1=sort(u);
    g=find(u1==a(rr(1,i),rr(2,i)),1,'last');
    ORD(i)=(FJ+1)^2+1-g;
    A2(:,rr(2,i))=0;
    b(b==rr(2,i))=[];
    A2(rr(2,i),b)=a(rr(2,i),b);
end