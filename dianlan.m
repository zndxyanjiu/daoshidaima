%MST的电缆选型
function [S2,rr] = dianlan(pop,Ir,x,y)
FJ=27;
%x=zeros(FJ+1,1);
%y=zeros(FJ+1,1);
%x(2:FJ+1)=xlsread('桂山数据.xlsx','A2:A28');
%y(2:FJ+1)=xlsread('桂山数据.xlsx','B2:B28');


% for j=1:FJ
%    pop(j)=order(j);  %由MST解初始化
% end
% pop(FJ+1)=uu;  %中心位置初始化
% pop(FJ+2)=vv;
 %x(1)=pop(FJ+1);y(1)=pop(FJ+2); 
a=zeros(FJ+1,FJ+1);
for i=1:1:FJ+1
    for j=1:1:FJ+1
        a(i,j)=sqrt((x(i)-x(j))^2+(y(i)-y(j))^2);
    end
end
b=linspace(2,FJ+1,FJ);
k1=zeros(FJ+1,FJ+1);
k1(1,:)=a(1,:);
r=zeros(2,FJ);
for i=1:FJ
u=reshape(k1,1,(FJ+1)^2);
u1=sort(u);
[I,J]=ind2sub(size(k1), find(k1==u1(((FJ+1)^2+1)-pop(i))));
r(1,i)=I(1);
r(2,i)=J(1);
k1(:,J(1))=0;
b(b==J(1))=[];
k1(J(1),b)=a(J(1),b);
end
k1=zeros(FJ+1,FJ+1);
for i=1:length(r(1,:))
    k1(r(1,i),r(2,i))=1;
end
P=dgraf(k1); %P为可达矩阵
for i=1:FJ
    L=[find(P(r(2,i),:)==1),r(2,i)];%连接的风机集合
    num=length(L);
    II(r(2,i))=0;
    for j=1:num
    II(r(2,i))=II(r(2,i))+Ir(L(j)-1);
    end
end
for i=2:FJ+1
    if II(i)<=175
        Sr(i)=1;
    elseif II(i)<=255&&II(i)>175
        Sr(i)=2; 
    elseif II(i)<=335&&II(i)>255
        Sr(i)=3; 
    elseif II(i)<=430&&II(i)>335
        Sr(i)=4; 
    elseif II(i)<=550&&II(i)>430
        Sr(i)=5; 
    elseif II(i)<=630&&II(i)>550
        Sr(i)=6; 
    elseif II(i)>630
        Sr(i)=7; 
    end 
end
for i=1:FJ %电缆后连接的风机序号
        S2(i)=Sr(i+1);
end



rr=zeros(2,FJ);
a1=zeros(FJ+1,FJ+1);
    for i=1:FJ
        a1(1,i)=sqrt((x(i)-x(1))^2+(y(i)-y(1))^2);
        for j=1:FJ
            a1(i,j)=sqrt((x(i)-x(j))^2+(y(i)-y(j))^2);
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
